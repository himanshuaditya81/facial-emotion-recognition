import os

base_dir = "data/raw/archive"
train_dir = os.path.join(base_dir, "train")
test_dir = os.path.join(base_dir, "test")

print("Base dir exists:", os.path.exists(base_dir))
print("Train dir:", train_dir, "->", os.path.exists(train_dir))
print("Test dir:", test_dir, "->", os.path.exists(test_dir))

if os.path.exists(train_dir):
    emotions = sorted(os.listdir(train_dir))
    print("Emotions:", emotions)
    for emo in emotions:
        emo_dir = os.path.join(train_dir, emo)
        if os.path.isdir(emo_dir):
            n = len(os.listdir(emo_dir))
            print(f"{emo}: {n} training images")
