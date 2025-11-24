import numpy as np
import cv2
from pathlib import Path
import warnings
import logging
import time
import argparse

from n2v.models import N2VConfig, N2V
from n2v.internals.N2V_DataGenerator import N2V_DataGenerator
import matplotlib.pyplot as plt

# --- Logging setup ---
logging.basicConfig(
    format='[%(asctime)s][%(levelname)s] %(message)s',
    level=logging.INFO
)

# --- Patch: Fix Keras 3.x checkpoint naming bug ---
import keras
from keras.callbacks import ModelCheckpoint

class _PatchedModelCheckpoint(ModelCheckpoint):
    def __init__(self, filepath, *args, **kwargs):
        if kwargs.get("save_weights_only", False) and not str(filepath).endswith(".weights.h5"):
            filepath = str(filepath).replace(".h5", ".weights.h5")
        elif not kwargs.get("save_weights_only", False) and not str(filepath).endswith(".h5"):
            filepath = str(filepath).replace(".weights.h5", ".h5")
        super().__init__(filepath, *args, **kwargs)

def patch_keras_checkpoint():
    keras.callbacks.ModelCheckpoint = _PatchedModelCheckpoint

# --- Suppress expected warnings ---
warnings.filterwarnings("ignore", message="The name tf.placeholder is deprecated.*")

# --- Config ---
MODEL_NAME = "n2v_astro_model"
MODEL_BASEDIR = Path("./models")
PATCH_SHAPE = (64, 64)
NUM_EPOCHS = 50
STEPS_PER_EPOCH = 200
BATCH_SIZE = 8
RANDOM_SEED = 42

def load_images(pattern: str):
    """Load grayscale images, normalize to [0,1]."""
    files = list(Path(".").glob(pattern))
    if not files:
        raise FileNotFoundError(f"No image files found matching '{pattern}'.")
    imgs = []
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            logging.warning(f"Could not read image: {f}")
            continue
        imgs.append(img.astype(np.float32) / 255.0)
    if not imgs:
        raise RuntimeError("No valid images loaded.")
    X = np.stack(imgs, axis=0)
    X = np.expand_dims(X, -1)
    logging.info(f"Loaded {len(imgs)} images, shape: {X.shape}")
    return X

def generate_patches(X, patch_shape, seed=RANDOM_SEED):
    datagen = N2V_DataGenerator()
    np.random.seed(seed)
    patches = datagen.generate_patches_from_list([X], shape=patch_shape)
    logging.info(f"Generated {patches.shape[0]} patches of shape {patch_shape}")
    return patches

def train_denoiser(image_pattern="Night_Sky.jpg"):
    """Train Noise2Void once and save weights."""
    t0 = time.time()
    patch_keras_checkpoint()

    X = load_images(image_pattern)
    patches = generate_patches(X, PATCH_SHAPE)

    split_index = int(len(patches) * 0.9)
    X_train, X_val = patches[:split_index], patches[split_index:]

    config = N2VConfig(
        X_train,
        unet_kern_size=3,
        train_steps_per_epoch=STEPS_PER_EPOCH,
        train_epochs=NUM_EPOCHS,
        train_batch_size=BATCH_SIZE,
        unet_n_depth=2,
        unet_n_first=32,
        unet_residual=True,
        n2v_perc_pix=0.198,
        n2v_patch_shape=PATCH_SHAPE,
        n2v_manipulator="uniform_withCP",
        n2v_neighborhood_radius=5,
        train_patience=10,
    )
    config.train_checkpoint = 'weights_best.weights.h5'
    config.train_checkpoint_last = 'weights_last.weights.h5'

    model = N2V(config, name=MODEL_NAME, basedir=MODEL_BASEDIR)

    # Patch save_weights bug
    original_save_weights = model.keras_model.save_weights
    def patched_save_weights(filepath, *args, **kwargs):
        if str(filepath).endswith(".h5") and not str(filepath).endswith(".weights.h5"):
            filepath = str(filepath).replace(".h5", ".weights.h5")
        return original_save_weights(filepath, *args, **kwargs)
    model.keras_model.save_weights = patched_save_weights

    try:
        model.train(X_train, X_val)
    finally:
        model.keras_model.save_weights = original_save_weights

    # Save final weights
    model.keras_model.save_weights(str(model.logdir / 'final_weights.weights.h5'))
    logging.info(f"✅ Training completed in {time.time()-t0:.1f} sec, weights saved to {MODEL_BASEDIR / MODEL_NAME}")

def denoise_image(image_path, weights_path="./models/n2v_astro_model/final_weights.weights.h5", output_path="Night_Sky_denoised.jpg"):
    """Load pretrained N2V model and denoise a new image quickly."""
    if not Path(weights_path).exists():
        raise FileNotFoundError(f"Model weights not found at {weights_path}. Please run training first.")

    # Load model
    model = N2V(config=None, name=MODEL_NAME, basedir=MODEL_BASEDIR)
    model.load_weights(weights_path)

    # Load image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    img = np.expand_dims(img, (0, -1))  # shape (1, H, W, 1)

    # Predict
    pred_img = model.predict(img[0], axes='YXC', n_tiles=(2, 2, 1))
    pred_img_display = (pred_img[:, :, 0] * 255).astype(np.uint8)

    # Save result
    cv2.imwrite(output_path, pred_img_display)
    logging.info(f"✅ Denoised image saved to '{output_path}'")
    return output_path

def main():
    parser = argparse.ArgumentParser(description="Noise2Void Denoiser for Night Sky Images")
    parser.add_argument("--mode", choices=["train", "denoise"], required=True, help="Choose 'train' or 'denoise'")
    parser.add_argument("--image", default="Night_Sky.jpg", help="Input image or training image pattern")
    args = parser.parse_args()

    if args.mode == "train":
        train_denoiser(args.image)
    elif args.mode == "denoise":
        denoise_image(args.image)

if __name__ == "__main__":
    main()




'''
Train To Denoise
python denoiser.py --mode train --image "Night_Sky.jpg"

Using To Denoise
python denoiser.py --mode denoise --image "Night_Sky.jpg"
'''