"""
Entry point: starts the Sudoku solver GUI and opens it in your web browser.

    python src/main.py

Stop it with Ctrl + C in the terminal.
"""
import os
import subprocess
import sys
import threading
import webbrowser

URL = "http://localhost:8501"


def main():
    """Start the Streamlit GUI (src/gui/app.py) and open the browser after a few seconds."""
    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gui", "app.py")
    print(f"Starting the GUI at {URL} (press Ctrl + C to stop) ...")
    # headless = no first-run questions in the terminal; we open the browser ourselves
    threading.Timer(3.0, lambda: webbrowser.open(URL)).start()
    subprocess.run([sys.executable, "-m", "streamlit", "run", app, "--server.headless", "true",
                    "--server.port", "8501", "--browser.gatherUsageStats", "false"])


if __name__ == "__main__":
    main()
