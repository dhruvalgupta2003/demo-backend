import uvicorn
import sys
import os
# Add the current directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

if __name__ == "__main__":
    try:
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=8001,
            reload=True,
            # log_level="info"  # Added for better error visibility
        )
    except Exception as e:
        print(f"Error starting server: {e}")