import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.utils import save_image
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# ====== CONFIG =======
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Model parameters
BATCH_SIZE = 64
LATENT_DIM = 128
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
IMG_SIZE = 128  # Resize images
BETA = 1.0  # KL divergence weight (for beta-VAE, can adjust this)

# Paths
train_dir = '/home/vu-lab03-pc39/dl/dataset_split/train'
test_dir = '/home/vu-lab03-pc39/dl/dataset_split/test'
model_save_path = '/home/vu-lab03-pc39/dl/vae_crowd.pth'
results_dir = '/home/vu-lab03-pc39/dl/results'

# Create results directory if it doesn't exist
os.makedirs(results_dir, exist_ok=True)

# ====== DATA LOADER =======
# Enhanced transforms for better generalization
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),  # Slight color augmentation
    transforms.RandomHorizontalFlip(),  # Random horizontal flips
    transforms.ToTensor(),
])

# For test set - no augmentation
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

print("Loading datasets...")
train_dataset = ImageFolder(train_dir, transform=transform)
test_dataset = ImageFolder(test_dir, transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)  # 1 image at a time for anomaly detection

print(f"Train dataset size: {len(train_dataset)}")
print(f"Test dataset size: {len(test_dataset)}")

# ====== VAE MODEL =======
class VAE(nn.Module):
    def __init__(self, latent_dim):
        super(VAE, self).__init__()
       
        # Encoder - improved architecture
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),  # (B,32,64,64)
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(32),
            
            nn.Conv2d(32, 64, 4, 2, 1), # (B,64,32,32)
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(64),
            
            nn.Conv2d(64, 128, 4, 2, 1),# (B,128,16,16)
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(128),
            
            nn.Conv2d(128, 256, 4, 2, 1),# (B,256,8,8)
            nn.LeakyReLU(0.2),
            nn.BatchNorm2d(256),
            
            nn.Flatten()
        )
       
        self.fc_mu = nn.Linear(256*8*8, latent_dim)
        self.fc_logvar = nn.Linear(256*8*8, latent_dim)
       
        # Decoder - improved architecture
        self.fc_decode = nn.Linear(latent_dim, 256*8*8)
       
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), # (B,128,16,16)
            nn.ReLU(),
            nn.BatchNorm2d(128),
            
            nn.ConvTranspose2d(128, 64, 4, 2, 1),  # (B,64,32,32)
            nn.ReLU(),
            nn.BatchNorm2d(64),
            
            nn.ConvTranspose2d(64, 32, 4, 2, 1),   # (B,32,64,64)
            nn.ReLU(),
            nn.BatchNorm2d(32),
            
            nn.ConvTranspose2d(32, 3, 4, 2, 1),    # (B,3,128,128)
            nn.Sigmoid()
        )
       
    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
   
    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            # During inference, just return the mean
            return mu
   
    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(-1, 256, 8, 8)
        return self.decoder(h)
   
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar

# ====== LOSS FUNCTION =======
def vae_loss(x_recon, x, mu, logvar, beta=1.0):
    # MSE reconstruction loss
    recon_loss = nn.functional.mse_loss(x_recon, x, reduction='sum')
    
    # KL divergence
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    # Total loss with beta weighting for KL term (beta-VAE)
    return recon_loss + beta * kl_div, recon_loss, kl_div

# ====== TRAINING =======
def train_vae():
    vae = VAE(latent_dim=LATENT_DIM).to(device)
    optimizer = optim.Adam(vae.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    
    # Training loop
    train_losses = []
    recon_losses = []
    kl_losses = []
    
    print("Starting training...")
    vae.train()
    for epoch in range(NUM_EPOCHS):
        total_loss = 0
        total_recon_loss = 0
        total_kl_loss = 0
        
        for batch_idx, (images, _) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")):
            images = images.to(device)
           
            optimizer.zero_grad()
            recon_images, mu, logvar = vae(images)
            loss, recon_loss, kl_loss = vae_loss(recon_images, images, mu, logvar, beta=BETA)
            loss.backward()
            optimizer.step()
           
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_kl_loss += kl_loss.item()
            
            # Save sample reconstructions periodically
            if batch_idx % 100 == 0:
                comparison = torch.cat([images[:8], recon_images[:8]])
                save_image(comparison.cpu(), 
                          os.path.join(results_dir, f'reconstruction_epoch_{epoch+1}_batch_{batch_idx}.png'), 
                          nrow=8)
        
        # Average losses for the epoch
        avg_loss = total_loss / len(train_loader.dataset)
        avg_recon_loss = total_recon_loss / len(train_loader.dataset)
        avg_kl_loss = total_kl_loss / len(train_loader.dataset)
        
        train_losses.append(avg_loss)
        recon_losses.append(avg_recon_loss)
        kl_losses.append(avg_kl_loss)
        
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], "
              f"Loss: {avg_loss:.4f}, "
              f"Recon Loss: {avg_recon_loss:.4f}, "
              f"KL Loss: {avg_kl_loss:.4f}")
        
        # Learning rate scheduling
        scheduler.step(avg_loss)
        print(f"Current learning rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save model checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': vae.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, os.path.join(results_dir, f'vae_checkpoint_epoch_{epoch+1}.pth'))
    
    # Plot training curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(recon_losses, label='Reconstruction Loss')
    plt.plot(kl_losses, label='KL Divergence')
    plt.xlabel('Epoch')
    plt.ylabel('Loss Components')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'training_curves.png'))
    
    # Save final model
    torch.save(vae.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")
    
    return vae

# ====== ANOMALY DETECTION =======
def detect_anomalies(vae, threshold=None):
    vae.eval()
    anomaly_scores = []
    filenames = []
    labels = []
    
    print("Running anomaly detection...")
    with torch.no_grad():
        for idx, (images, class_labels) in enumerate(tqdm(test_loader)):
            images = images.to(device)
            recon_images, mu, logvar = vae(images)
            
            # Calculate reconstruction error (pixel-wise MSE)
            recon_error = nn.functional.mse_loss(recon_images, images, reduction='sum').item()
            
            # Normalize by image size
            recon_error = recon_error / (images.shape[2] * images.shape[3] * images.shape[1])
            
            anomaly_scores.append(recon_error)
            labels.append(class_labels.item())
            
            # Get the original filename (this depends on your dataset structure)
            img_path = test_dataset.imgs[idx][0]
            filename = os.path.basename(img_path)
            filenames.append(filename)
            
            # Save reconstruction for every test image
            if idx < 100 or recon_error > np.percentile(anomaly_scores, 90):  # Save first 100 and high anomaly score images
                comparison = torch.cat([images, recon_images])
                save_image(comparison.cpu(), 
                          os.path.join(results_dir, f'anomaly_test_{idx}_{recon_error:.4f}.png'), 
                          nrow=2)
    
    # Convert to numpy arrays
    anomaly_scores = np.array(anomaly_scores)
    labels = np.array(labels)
    
    # If no threshold provided, we can set it based on percentile
    if threshold is None:
        threshold = np.percentile(anomaly_scores, 95)  # Top 5% as anomalies
    
    # Classify as anomaly if score > threshold
    predictions = (anomaly_scores > threshold).astype(int)
    
    # Create results DataFrame and save
    import pandas as pd
    results_df = pd.DataFrame({
        'filename': filenames,
        'anomaly_score': anomaly_scores,
        'is_anomaly': predictions,
        'label': labels
    })
    
    results_df.sort_values('anomaly_score', ascending=False, inplace=True)
    results_df.to_csv(os.path.join(results_dir, 'anomaly_detection_results.csv'), index=False)
    
    # Show top anomalies
    top_k = 20  # Show top 20 anomalies
    sorted_idx = np.argsort(anomaly_scores)[::-1]  # highest reconstruction error = most anomalous
    
    print("\nTop Anomalous Images:")
    
    # Create a directory for anomalies
    anomaly_dir = os.path.join(results_dir, 'top_anomalies')
    os.makedirs(anomaly_dir, exist_ok=True)
    
    # Save and display top anomalies
    for i in range(min(top_k, len(sorted_idx))):
        idx = sorted_idx[i]
        image, label = test_dataset[idx]
        recon_image, _, _ = vae(image.unsqueeze(0).to(device))
        
        # Save original and reconstruction side by side
        comparison = torch.cat([image.unsqueeze(0), recon_image.cpu()])
        save_path = os.path.join(anomaly_dir, f'anomaly_{i}_score_{anomaly_scores[idx]:.4f}.png')
        save_image(comparison, save_path, nrow=2)
        print(f"Saved {save_path} with anomaly score {anomaly_scores[idx]:.4f}")
    
    # Visualize anomaly score distribution
    plt.figure(figsize=(10, 6))
    plt.hist(anomaly_scores, bins=50, alpha=0.7)
    plt.axvline(x=threshold, color='r', linestyle='--', label=f'Threshold: {threshold:.4f}')
    plt.xlabel('Anomaly Score')
    plt.ylabel('Count')
    plt.title('Distribution of Anomaly Scores')
    plt.legend()
    plt.savefig(os.path.join(results_dir, 'anomaly_score_distribution.png'))
    
    # Return the results
    return anomaly_scores, results_df

# ====== Generate samples from the latent space =======
def generate_samples(vae, num_samples=10):
    vae.eval()
    with torch.no_grad():
        # Sample from standard normal distribution
        z = torch.randn(num_samples, LATENT_DIM).to(device)
        
        # Decode the latent vectors
        samples = vae.decode(z)
        
        # Save the generated samples
        save_image(samples.cpu(), os.path.join(results_dir, 'generated_samples.png'), nrow=5)
        print(f"Generated samples saved to {os.path.join(results_dir, 'generated_samples.png')}")

# ====== MAIN FUNCTION =======
if __name__ == "__main__":
    print("Starting VAE training and anomaly detection pipeline...")
    
    # Train the VAE model
    vae = train_vae()
    
    # Detect anomalies
    anomaly_scores, results_df = detect_anomalies(vae)
    
    # Generate samples from the latent space
    generate_samples(vae)
    
    print(f"All results saved to {results_dir}")
    print("Done!")