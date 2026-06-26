import os
import sys
import subprocess
import time
import threading

def stream_output(process, prefix):
    """Streams output lines from a subprocess to console with a prefix."""
    try:
        for line in iter(process.stdout.readline, ''):
            if line:
                print(f"[{prefix}] {line.strip()}")
        process.stdout.close()
    except Exception as e:
        print(f"[{prefix}] Error streaming output: {e}")

def run():
    # 1. Install python dependencies if needed
    print("Step 1: Checking Python backend dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "backend/requirements.txt"])
        print("Python dependencies are up to date.")
    except Exception as e:
        print(f"Warning: Failed to install python dependencies automatically: {e}")
        print("Please run: pip install -r backend/requirements.txt manually.")
        
    # 2. Check if model is trained
    print("Step 2: Checking Machine Learning model status...")
    if not os.path.exists("backend/model.joblib") or not os.path.exists("backend/metrics.json"):
        print("Model assets missing. Running train.py to build the Random Forest model...")
        try:
            # Change directory to backend to run train.py
            train_path = os.path.join("backend", "train.py")
            subprocess.check_call([sys.executable, train_path])
        except Exception as e:
            print(f"Error training model: {e}")
            sys.exit(1)
    else:
        print("Trained Random Forest model is available.")

    # 3. Check node_modules
    print("Step 3: Checking React frontend dependencies...")
    if not os.path.exists("frontend/node_modules"):
        print("Frontend dependencies (node_modules) missing. Running 'npm install'...")
        try:
            # Run npm install inside frontend folder
            subprocess.check_call("npm install", shell=True, cwd="frontend")
        except Exception as e:
            print(f"Error running npm install: {e}")
            sys.exit(1)
    else:
        print("Frontend node modules are available.")

    # 4. Start backend
    print("\nStep 4: Launching FastAPI Backend Server on http://127.0.0.1:8000...")
    backend_script = os.path.join("backend", "main.py")
    backend_process = subprocess.Popen(
        [sys.executable, backend_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    # 5. Start frontend
    print("Step 5: Launching Vite React Frontend dev server...")
    frontend_process = subprocess.Popen(
        "npm run dev",
        shell=True,
        cwd="frontend",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    # Stream outputs in separate daemon threads
    t1 = threading.Thread(target=stream_output, args=(backend_process, "Backend Server"))
    t2 = threading.Thread(target=stream_output, args=(frontend_process, "Frontend Vite"))
    t1.daemon = True
    t2.daemon = True
    t1.start()
    t2.start()

    time.sleep(2) # Give servers a second to bind
    
    print("\n" + "="*70)
    print(" CARDIO GUARD AI IS FULLY OPERATIONAL!")
    print(" -> Python Backend REST API: http://127.0.0.1:8000")
    print(" -> React Frontend Dashboard: See Vite URL above (typically http://localhost:5173)")
    print(" -> What-If Sandbox & Model Analytics are fully active.")
    print(" PRESS Ctrl+C TO SHUT DOWN BOTH SERVERS GRACEFULLY.")
    print("="*70 + "\n")

    try:
        while True:
            time.sleep(1)
            # Check if processes died
            if backend_process.poll() is not None:
                print("Backend server terminated unexpectedly.")
                break
            if frontend_process.poll() is not None:
                print("Frontend server terminated unexpectedly.")
                break
    except KeyboardInterrupt:
        print("\nShutting down server processes...")
    finally:
        # Kill processes
        backend_process.terminate()
        frontend_process.terminate()
        try:
            backend_process.wait(timeout=2)
            frontend_process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            backend_process.kill()
            frontend_process.kill()
        print("Shutdown sequence complete. Goodbye!")

if __name__ == "__main__":
    # Ensure current working directory is the project root
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    run()
