# Use the full Python runtime image for better compatibility with scientific libraries
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Install necessary system dependencies for PostgreSQL, Images, AND Scientific Computing:
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    # Standard tools/libs
    git \
    curl \
    # Dependencies for psycopg2 (PostgreSQL)
    libpq-dev \
    # Dependencies for Pillow (Image Processing)
    libjpeg-dev \
    # Critical dependencies for scipy/scikit-learn compilation
    gfortran \
    #libatlas-base-dev \
    # Clean up APT lists to keep the image size small
    && rm -rf /var/lib/apt/lists/*

# Copy the dependencies file and install
COPY requirements.txt .
# This step should now have all system tools and libraries
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Expose port 80
EXPOSE 80

# Run the FastAPI app using Uvicorn
CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "80"]