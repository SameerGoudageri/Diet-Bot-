import time
from automation.retrain import retrain

# Simple time-based scheduler (academic-friendly)
# Retrains model every 24 hours

RETRAIN_INTERVAL = 24 * 60 * 60  # seconds

def start_scheduler():
    while True:
        print("Starting automated retraining...")
        retrain()
        print("Retraining completed. Sleeping...")
        time.sleep(RETRAIN_INTERVAL)

if __name__ == "__main__":
    start_scheduler()
