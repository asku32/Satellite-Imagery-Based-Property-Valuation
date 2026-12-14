#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
import numpy as np
import os
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tqdm import tqdm

# --- CONFIGURATION ---
IMAGE_DIR = 'data/images/train'  # Folder containing images
OUTPUT_FILE = 'image_features_checkpoint.csv'
BATCH_SIZE = 32
SAVE_EVERY = 500  # Save to disk every N images

# Load Data
df = pd.read_csv('train.csv') # Use your filename
all_ids = df['id'].unique()

# Initialize Model (One time setup)
model = ResNet50(weights='imagenet', include_top=False, pooling='avg')

# --- CHECK FOR EXISTING PROGRESS ---
if os.path.exists(OUTPUT_FILE):
    print("Found existing checkpoint. Resuming...")
    existing_df = pd.read_csv(OUTPUT_FILE)
    processed_ids = set(existing_df['id'].unique())
else:
    print("Starting fresh...")
    processed_ids = set()
    # Initialize CSV with headers if new
    dummy_feats = [f'img_feat_{i}' for i in range(2048)]
    pd.DataFrame(columns=['id'] + dummy_feats).to_csv(OUTPUT_FILE, index=False)

# Filter IDs that still need processing
ids_to_process = [x for x in all_ids if x not in processed_ids]
print(f"Remaining images to process: {len(ids_to_process)}")

# --- BATCH PROCESSING LOOP ---
batch_images = []
batch_ids = []

for i, img_id in tqdm(enumerate(ids_to_process), total=len(ids_to_process)):
    img_path = os.path.join(IMAGE_DIR, f"{img_id}.jpg")
    
    # 1. Load and Preprocess Image
    if os.path.exists(img_path):
        try:
            img = image.load_img(img_path, target_size=(224, 224))
            x = image.img_to_array(img)
            x = preprocess_input(x) # ResNet specific preprocessing
            batch_images.append(x)
            batch_ids.append(img_id)
        except Exception as e:
            print(f"Corrupt image {img_id}: {e}")
            # Optional: Add a placeholder of zeros if image fails?
    
    # 2. When batch is full, predict and save
    if len(batch_images) == BATCH_SIZE or (i == len(ids_to_process) - 1 and len(batch_images) > 0):
        # Stack images into a single array: (32, 224, 224, 3)
        batch_array = np.array(batch_images)
        
        # Predict batch (Much faster than one-by-one)
        preds = model.predict(batch_array, verbose=0)
        
        # Create temporary dataframe
        cols = [f'img_feat_{k}' for k in range(2048)]
        temp_df = pd.DataFrame(preds, columns=cols)
        temp_df['id'] = batch_ids
        
        # Append to CSV immediately
        temp_df.to_csv(OUTPUT_FILE, mode='a', header=False, index=False)
        
        # Reset batch
        batch_images = []
        batch_ids = []

print("Feature extraction complete!")


# In[4]:


import pandas as pd

# 1. Load the misaligned file
print("Reading corrupt CSV file...")
try:
    df = pd.read_csv('image_features_checkpoint.csv', header=None) # Read without header to see raw positions
except FileNotFoundError:
    print("Error: Could not find 'image_features_checkpoint.csv'. Please check the filename.")
    exit()

# 2. Identify Real IDs and Features
# In your corrupted file, the actual ID is likely in the LAST column.
# The previous code likely wrote: [feature_1, feature_2, ..., feature_2048, REAL_ID]
# But the header said:          [id,        img_feat_1, ..., img_feat_2047, img_feat_2048]

# We assume the last column holds the real ID
real_ids = df.iloc[:, -1] 

# The first N columns are the features
real_features = df.iloc[:, :-1]

# 3. Clean up the Header Row
# If the first row contains text strings like 'id' or 'img_feat', we need to drop it
if isinstance(real_ids.iloc[0], str): 
    # Drop the first row (the old bad header)
    real_ids = real_ids.iloc[1:]
    real_features = real_features.iloc[1:]

# 4. Create the Fixed DataFrame
# Generate correct feature names
feature_names = [f'img_feat_{i}' for i in range(real_features.shape[1])]
real_features.columns = feature_names

# Add the ID column back correctly
df_fixed = real_features.copy()
df_fixed['id'] = real_ids.values

# 5. Force ID to Integer (Critical for Merging)
try:
    df_fixed['id'] = df_fixed['id'].astype(float).astype('int64')
    print("Successfully converted IDs to integers.")
except Exception as e:
    print(f"Warning: Could not convert IDs to integer. Error: {e}")

# Reorder: Put ID first
cols = ['id'] + feature_names
df_fixed = df_fixed[cols]

# 6. Save the clean file
output_filename = 'image_features_fixed.csv'
df_fixed.to_csv(output_filename, index=False)

print(f"\nFixed file saved as '{output_filename}'")
print(f"Shape: {df_fixed.shape}")
print(f"First 5 IDs in fixed file: {df_fixed['id'].head().tolist()}")


# In[ ]:




