import sys
from train import train_model
from test import run_detection


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python main.py train   # to train model")
        print("  python main.py test    # to run live detection")
        return

    mode = sys.argv[1].lower()

    if mode == "train":
        print("Starting training...")
        train_model()

    elif mode == "test":
        print("Starting live mask detection...")
        run_detection()

    else:
        print("Invalid mode. Use 'train' or 'test'")


if __name__ == "__main__":
    main()
