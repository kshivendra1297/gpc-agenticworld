# Dockerfile
# Use an official Python runtime as a parent image
FROM python:3.12-slim-bookworm

# Set the working directory in the container
WORKDIR /app

# Copy requirements.txt and install Python dependencies
COPY requirements.txt ./
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code

COPY app.py ./
COPY agent.py ./
COPY param.json ./

# Expose the port that Gradio will listen on. Cloud Run uses PORT environment variable.
ENV PORT 8080
EXPOSE 8080

# Run the application using Gunicorn for production deployment
# CMD ["gunicorn", "--bind", "0.0.0.0:8080", "app:demo", "--worker-class", "uvicorn.workers.UvicornWorker"]
CMD ["python", "app.py"]