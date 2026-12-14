#!/usr/bin/env python
# coding: utf-8

# In[9]:


import os
import time
import requests
import pandas as pd
from tqdm import tqdm

# ================= USER CONFIG =================
MAPBOX_ACCESS_TOKEN = token 
IMAGE_SIZE = "224x224"
ZOOM_LEVEL = 19
MAP_STYLE = "satellite-v9"
SLEEP_TIME = 0.25
N_SAMPLES = None   # 🔴 None = FULL DATA
# ===============================================


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    return df[['id', 'lat', 'long']]


def build_image_url(lat, lon):
    return (
        f"https://api.mapbox.com/styles/v1/mapbox/{MAP_STYLE}/static/"
        f"{lon},{lat},{ZOOM_LEVEL}/"
        f"{IMAGE_SIZE}"
        f"?access_token={MAPBOX_ACCESS_TOKEN}"
    )


def download_image(url, save_path):
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            with open(save_path, "wb") as f:
                f.write(r.content)
            return True
    except Exception:
        pass
    return False


def fetch_images(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    failed = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        img_path = os.path.join(output_dir, f"{int(row['id'])}.jpg")

        if os.path.exists(img_path):
            continue

        success = download_image(
            build_image_url(row['lat'], row['long']),
            img_path
        )

        if not success:
            failed.append(row['id'])

        time.sleep(SLEEP_TIME)

    return failed


if __name__ == "__main__":

    df = load_data("train.csv")

    # FULL DATA
    output_dir = "data/images/train"

    failed_ids = fetch_images(df, output_dir)

    print("✅ Download complete")
    print("❌ Failed images:", len(failed_ids))


# In[8]:


import matplotlib.pyplot as plt
import cv2
import os
import pandas as pd
import random

# CONFIG
# Make sure this matches the CSV you actually have
CSV_PATH = "train.csv"  
IMAGE_DIR = "DSPROJECT/data/image_embeddings_sample.csv"
import cv2
import os
import pandas as pd
import random

# CONFIG
# Make sure this matches the CSV you actually have
CSV_PATH = "train.csv"  
IMAGE_DIR = "data/images/train"

def check_samples(csv_path, img_dir, n=10):
    df = pd.read_csv(csv_path)
    
    # Filter for IDs that actually have images downloaded
    available_imgs = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
    available_ids = [int(f.split('.')[0]) for f in available_imgs]
    df_valid = df[df['id'].isin(available_ids)]
    
    if df_valid.empty:
        print("No images found matching the CSV IDs!")
        return

    # Pick random samples
    samples = df_valid.sample(n)

    plt.figure(figsize=(20, 5))
    for i, (_, row) in enumerate(samples.iterrows()):
        img_id = int(row['id'])
        price = row['price']
        img_path = os.path.join(img_dir, f"{img_id}.jpg")
        
        plt.subplot(1, n, i + 1)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            plt.imshow(img)
            plt.title(f"ID: {img_id}\nPrice: ${price:,.0f}")
            plt.axis('off')
        else:
            plt.text(0.5, 0.5, "Error Loading", ha='center')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    check_samples(CSV_PATH, IMAGE_DIR)

def check_samples(csv_path, img_dir, n=100):
    df = pd.read_csv(csv_path)
    
    # Filter for IDs that actually have images downloaded
    available_imgs = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
    available_ids = [int(f.split('.')[0]) for f in available_imgs]
    df_valid = df[df['id'].isin(available_ids)]
    
    if df_valid.empty:
        print("No images found matching the CSV IDs!")
        return

    # Pick random samples
    samples = df_valid.sample(n)

    plt.figure(figsize=(20, 5))
    for i, (_, row) in enumerate(samples.iterrows()):
        img_id = int(row['id'])
        price = row['price']
        img_path = os.path.join(img_dir, f"{img_id}.jpg")
        
        plt.subplot(1, n, i + 1)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            plt.imshow(img)
            plt.title(f"ID: {img_id}\nPrice: ${price:,.0f}")
            plt.axis('off')
        else:
            plt.text(0.5, 0.5, "Error Loading", ha='center')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    check_samples(CSV_PATH, IMAGE_DIR)


# In[ ]:


import numpy as np
import pandas as pd
import os
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tqdm import tqdm

# CONFIG
IMAGE_DIR = ""
OUTPUT_FEATURES_FILE = "image_features.csv"

def extract_features():
    # Load ResNet50 pre-trained on ImageNet, without the classification layer
    # pooling='avg' gives us a 1D vector for each image
    model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    
    feature_dict = {}
    
    # Get list of all images
    img_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith('.jpg')]
    
    print(f"Found {len(img_files)} images. Starting feature extraction...")
    
    for img_file in tqdm(img_files):
        img_id = int(img_file.split('.')[0])
        img_path = os.path.join(IMAGE_DIR, img_file)
        
        try:
            # Load and preprocess image
            img = image.load_img(img_path, target_size=(224, 224))
            x = image.img_to_array(img)
            x = np.expand_dims(x, axis=0)
            x = preprocess_input(x)
            
            # Extract features
            features = model.predict(x, verbose=0)
            
            # Flatten to 1D array and store
            feature_dict[img_id] = features.flatten()
            
        except Exception as e:
            print(f"Error processing {img_id}: {e}")

    # Convert to DataFrame
    print("Creating DataFrame...")
    feat_df = pd.DataFrame.from_dict(feature_dict, orient='index')
    
    # Rename columns to img_0, img_1, ...
    feat_df.columns = [f"img_{i}" for i in range(feat_df.shape[1])]
    
    # Reset index to get 'id' as a column
    feat_df.index.name = 'id'
    feat_df.reset_index(inplace=True)
    
    # Save to CSV
    feat_df.to_csv(OUTPUT_FEATURES_FILE, index=False)
    print(f"Saved features for {len(feat_df)} images to {OUTPUT_FEATURES_FILE}")

if __name__ == "__main__":
    extract_features()

