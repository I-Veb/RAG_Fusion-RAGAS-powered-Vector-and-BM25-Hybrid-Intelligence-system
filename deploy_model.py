import subprocess

def deploy():
    """Build and push Docker container"""
    subprocess.run(["docker", "build", "-t", "rag-api:latest", "."])
    subprocess.run(["docker", "push", "my-registry/rag-api:latest"])