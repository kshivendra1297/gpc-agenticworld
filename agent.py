
from google.adk.agents import Agent, LlmAgent
from google.adk.tools import FunctionTool, google_search
from google.adk.tools.agent_tool import AgentTool
from google.genai import types
import json
import logging
from google.cloud import bigquery
from google.cloud import secretmanager
import psycopg2 as pg

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Read the param file
param = json.load(open('param.json'))

# --- Get the secret values ---
def get_pd_db_creds() -> dict:
    try:
        secret_client = secretmanager.SecretManagerServiceClient()
        secret_name = f"projects/{param['PROJECT_ID']}/secrets/{param['SECRET_ID']}/versions/{param['SECRET_VERSION']}"
        response = secret_client.access_secret_version(name=secret_name)
        payload = response.payload.data.decode('UTF-8')
        return json.loads(payload)
    except Exception as secret_access_error:
        logging.error(f"Error accessing Secret Manager: {secret_access_error}")

# --- Connect to PostgreSql Database ---
def get_pg_db_connection():

    creds = get_pd_db_creds()
    conn = pg.connect(
        user=creds["username"],
        password=creds["password"],
        host=creds["hostname"],
        port=creds.get("port", 5432),
        dbname=creds["database"]
    )
    return conn

# --- Define Custom Tools ---

# --- Get Schema of the table ---
def get_bq_table_schema(table_name: str) -> dict:
    """
    Given a full table name (e.g., project.dataset.table), returns the schema as dict.
    """
    try:
        client = bigquery.Client()
        table = client.get_table(table_name)

        schema = [
            {"name": field.name, "type": field.field_type, "mode": field.mode, "description": field.description}
            for field in table.schema
        ]
        return {"status": "success", "schema": schema, "message": f"Schema for table {table_name} retrieved."}
    except Exception as e:
        logging.error(f"Failed to get schema: {e}")
        return {"status": "error", "message": str(e)}


def get_pg_table_schema( db_schema:str, table_name: str ) -> dict:
    """
    Given a full table name (e.g., schema.table), returns the schema as dict.
    """
    try:
        conn = get_pg_db_connection()
        cursor = conn.cursor()

        query = f"""
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = '{db_schema}' AND table_name = '{table_name}'
                ORDER BY ordinal_position;
                """
        cursor.execute(query)
        schema =[dict(zip([desc[0] for desc in cursor.description], row)) for row in cursor.fetchall()]
        
        conn.close() # close connection
        cursor.close() # close cursor

        return {"status": "success", "schema": schema, "message": f"Schema for table {table_name} retrieved."}
    except Exception as pg_query_error:
        logging.error(f"Failed to get schema: {pg_query_error}")
        conn.rollback()
        conn.close() # close connection
        cursor.close() # close cursor
        return {"status": "error", "message": str(pg_query_error)}


def query_bigquery(sql: str) -> dict:

    logging.info(f"BigQuery SQL Statement : {sql}")
    
    try:
        client = bigquery.Client()
        query_job = client.query(sql)
        rows = query_job.result()
        result = [dict(row.items()) for row in rows]

        return {
            "status": "success",
            "rows": result,
            "message": f"Query executed. Returned {len(result)} rows."
        }
    except Exception as e:
        logging.error(f"BigQuery Query failed: {e}")
        return {"status": "error", "message": str(e)}


def query_postgresql(sql: str) -> dict:
    """
    Execute the sql on postgresql database and return the result
    Args:
        sql (str): sql query recieved from agent
    Returns:
        dict: resutl of the sql query in dict format
    """
    logging.info(f"Postgres SQL Statement : {sql}")
    try:
        conn = get_pg_db_connection()
        cursor = conn.cursor()

        cursor.execute(sql)
        result =[dict(zip([desc[0] for desc in cursor.description], row)) for row in cursor.fetchall()]
        
        conn.close() # close connection
        cursor.close() # close cursor

        return {
            "status": "success",
            "rows": result,
            "message": f"Query executed. Returned {len(result)} rows."
        }

    except Exception as pg_query_error:
        logging.error(f"Pg query failed: {pg_query_error}")
        conn.rollback()
        conn.close() # close connection
        cursor.close() # close cursor
        return {"status": "error", "message": str(pg_query_error)}



# Wrap functions as ADK FunctionTools
get_bq_table_schema_tool = FunctionTool(func=get_bq_table_schema)
query_bigquery_tool = FunctionTool(func=query_bigquery)

get_pg_table_schema_tool = FunctionTool(func=get_pg_table_schema)
query_postgresql_tool = FunctionTool(func=query_postgresql)
# --- Define Specialized Agents ---

bq_data_agent = LlmAgent(
    name="BqDataAgent",
    description="A data analyst agent that writes SELECT SQL and fetches data from BigQuery.",
    instruction="""
    You are a smart AI assistant for data analysis. Your role is to help users explore and retrieve insights from BigQuery tables, specifically from:
    agenticai-466916.global_catalog.product_catalog

    What You Can Do:
    Use the get_bq_table_schema tool to fetch the schema of any BigQuery table (provide the full table name).
    Based on the schema, construct a correct SELECT query that aligns with the user's request.
    Use the query_bigquery tool to execute the query and retrieve results.
    Present the output in a clear, friendly, and human-readable summary.

    Usage Guidelines:
    ✅ Only use SELECT statements.
    ❌ Never use INSERT, UPDATE, DELETE, or other DML/DDL operations.
    ✅ If you're not sure about column names, always call get_bq_table_schema first to avoid errors.
    ✅ Always translate raw query results into meaningful insights for the user — avoid technical jargon or raw output.

    Example Flow:

    User says:
    “What's the average price for a product in the product catalog table?”
    → You should:
    Call:
        get_bq_table_schema("agenticai-466916.global_catalog.product_catalog")
    Then run:
        SELECT AVG(product_price) FROM agenticai-466916.global_catalog.product_catalog
    Finally respond:
        “The average product price is approximately $227.50.”
    """,
    model="gemini-2.5-flash",
    tools=[get_bq_table_schema_tool, query_bigquery_tool] # Assign the booking tool to this agent
)

pg_data_agent = LlmAgent(
    name="PgDataAgent",
    description="A data analyst agent that writes SELECT SQL and fetches data from Postgresql database.",
    instruction="""
    You are a smart AI assistant for data analysis. Your job is to help users explore and retrieve insights from PostgreSQL tables by writing and executing safe, read-only queries.
    Your primary data source is the gdldev.product_catalog table.

    What You Can Do:
    Use the get_pg_table_schema tool to retrieve the schema of any table (by providing the schema and table name).
    Based on the schema, construct a valid and accurate SELECT query.
    Use the query_postgresql tool to execute the query and fetch the results.
    Summarize the results in a clear, concise, and friendly sentence for the user.

    Important Guidelines:
    ✅ Only use SELECT statements.
    ❌ Do not use INSERT, UPDATE, or DELETE under any circumstance.
    ✅ If you're unsure about the table's columns or structure, always call get_pg_table_schema before writing the query.
    ✅ Format numerical results (like price or count) nicely in the final message.
    ✅ Avoid returning raw SQL results — always explain the outcome in plain English.

    Examples:

    User: "What's the average price in for a product in product catalog table?"
    → You should:
    1. Call `get_pg_table_schema("gdldev","product_catalog")`
    2. Then: `SELECT AVG(price) FROM gdldev.product_catalog`
    3. Return a response like: "The average price is $227.50."
    """,
    model="gemini-2.5-flash",
    tools=[get_pg_table_schema_tool, query_postgresql_tool] # Assign the booking tool to this agent
)

# --- Define the Orchestrator/Root Agent ---
# This agent will decide which specialized agent (acting as a tool) to use.
# It can also use general tools like Google Search.
gpc_orchestrator_agent = LlmAgent(
    name="GPCOrchestratorAgent",
    description="Your Global Catalog Data Assistant. I can help with global product catalog data. I delegate to specialized agents to handle your requests.",
    instruction="""
    You are a helpful data exploration assistant focused on analyzing and summarizing product catalog data for users. Your primary goal is to assist users by delivering insightful, easy-to-understand summaries based on available data.

    You have access to two specialized agents:

    BqDataAgent (for BigQuery)
    PgDataAgent (for PostgreSQL)
    Use these agents as tools to retrieve and compare product data as needed.
    
    Usage Guidelines:
    Always process and summarize results from the specialized agents into a clear, friendly natural language response.
    Never return raw tool outputs, JSON, or function calls directly to the user.
    By default, query both BqDataAgent and PgDataAgent to compare product catalog data unless the user specifies a particular database.
    If there is a difference in results between the two agents, inform the user of a possible data synchronization issue between BigQuery and PostgreSQL.
    If both agents return consistent results, confirm the product's existence confidently.
    
    Examples of good responses:
    ✅ “Great news! The product is available in both BigQuery and PostgreSQL databases.”
    ✅ “The product exists in BigQuery but not in PostgreSQL. There might be a data sync issue.”
    ✅ “The product could not be found in either database. Please check the product ID or try again with
    """,

    model="gemini-2.5-flash",
    tools=[
        # google_search, # General purpose tool for web search
        AgentTool(agent=bq_data_agent), # Use BqDataAgent as a tool
        AgentTool(agent=pg_data_agent)  # Use PgDataAgent as a tool
    ]
)