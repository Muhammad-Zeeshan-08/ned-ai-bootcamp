"""Run before starting FastAPI. The API uses 36 homes and three input fields."""
from housing import save_api_model

if __name__ == "__main__":
    print("Saved the fitted price pipeline to", save_api_model())
    print("Start the server with python -m uvicorn api:app --port 8000")
