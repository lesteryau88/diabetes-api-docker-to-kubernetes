# Start with the base Jupyter image we used before
FROM jupyter/base-notebook:x86_64-python-3.11

# Copy our requirements file into the container
COPY requirements.txt /tmp/requirements.txt

# Install our Python libraries
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Set the working directory
WORKDIR /home/jovyan/work