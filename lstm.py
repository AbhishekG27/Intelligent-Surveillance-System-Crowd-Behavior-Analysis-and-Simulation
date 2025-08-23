import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Constants
SEQ_LENGTH = 5  # Length of input sequence (5 images)
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.001
HIDDEN_SIZE = 256
IMAGE_SIZE = 224  # ResNet expects 224x224 images
NUM_CLASSES = 3   # Low, Medium, High
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# Define label mapping
label_map = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

inv_label_map = {v: k for k, v in label_map.items()}

# Data preprocessing transformations
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet stats
])

# Custom dataset class for traffic data
class TrafficSequenceDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform
        self.sequences = []
        self.labels = []
        
        # Create sequences of 5 consecutive images and their labels
        for i in range(len(image_paths) - SEQ_LENGTH):
            seq = image_paths[i:i+SEQ_LENGTH]
            next_img = image_paths[i+SEQ_LENGTH]
            
            # Extract label from filename (last character before extension)
            next_label = int(os.path.basename(next_img).split('_')[-1].split('.')[0])
            
            self.sequences.append(seq)
            self.labels.append(next_label)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        img_sequence = self.sequences[idx]
        label = self.labels[idx]
        
        # Load and transform images
        images = []
        for img_path in img_sequence:
            img = Image.open(img_path).convert('RGB')
            if self.transform:
                img = self.transform(img)
            images.append(img)
        
        # Stack images to create a sequence
        img_sequence_tensor = torch.stack(images)
        return img_sequence_tensor, torch.tensor(label, dtype=torch.long)

# Feature Extractor (using pre-trained ResNet18)
class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        # Using a CNN backbone to extract features
        resnet = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=True)
        # Remove the last FC layer
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        
    def forward(self, x):
        batch_size, seq_len, c, h, w = x.shape
        # Reshape for CNN
        x = x.view(batch_size * seq_len, c, h, w)
        # Extract features
        features = self.features(x)
        # Reshape back to sequence format
        features = features.view(batch_size, seq_len, -1)
        return features

# LSTM Model for traffic prediction
class TrafficLSTM(nn.Module):
    def __init__(self, feature_size=512, hidden_size=256, num_layers=2, num_classes=3):
        super(TrafficLSTM, self).__init__()
        self.feature_extractor = FeatureExtractor()
        self.lstm = nn.LSTM(feature_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        # Extract features from each image in the sequence
        features = self.feature_extractor(x)
        
        # Pass features through LSTM
        lstm_out, _ = self.lstm(features)
        
        # Use only the final time step output
        out = lstm_out[:, -1, :]
        
        # Apply dropout and final classification
        out = self.dropout(out)
        out = self.fc(out)
        return out

def load_dataset(data_dir):
    # Get all image paths
    all_images = []
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith(('.jpg', '.jpeg', '.png')):
                all_images.append(os.path.join(root, file))
    
    # Sort to ensure chronological order
    all_images.sort()
    
    # Split into train and test sets
    train_imgs, test_imgs = train_test_split(all_images, test_size=0.2, random_state=42)
    
    # Create datasets
    train_dataset = TrafficSequenceDataset(train_imgs, transform)
    test_dataset = TrafficSequenceDataset(test_imgs, transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    return train_loader, test_loader

def train_model(model, train_loader, test_loader, criterion, optimizer, epochs):
    train_losses = []
    test_losses = []
    train_accuracies = []
    test_accuracies = []
    best_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Training loop
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Backward and optimize
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = correct / total
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_acc)
        
        # Validation loop
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_epoch_loss = val_running_loss / len(test_loader.dataset)
        val_epoch_acc = val_correct / val_total
        test_losses.append(val_epoch_loss)
        test_accuracies.append(val_epoch_acc)
        
        print(f'Epoch {epoch+1}/{epochs}, '
              f'Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.4f}, '
              f'Val Loss: {val_epoch_loss:.4f}, Val Acc: {val_epoch_acc:.4f}')
        
        # Save the best model
        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            torch.save(model.state_dict(), 'best_traffic_lstm_model.pth')
            print(f"Saved improved model with accuracy: {best_acc:.4f}")
    
    # Save the final model regardless
    torch.save(model.state_dict(), 'final_traffic_lstm_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_losses,
        'test_loss': test_losses,
        'train_acc': train_accuracies,
        'test_acc': test_accuracies
    }, 'traffic_lstm_checkpoint.pth')
    
    return train_losses, test_losses, train_accuracies, test_accuracies

def evaluate_model(model, test_loader):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    class_report = classification_report(all_labels, all_preds, target_names=list(label_map.keys()))
    
    print(f"\nTest Accuracy: {accuracy:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(class_report)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=list(label_map.keys()), yticklabels=list(label_map.keys()))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    
    # Plot training curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train')
    plt.plot(test_losses, label='Validation')
    plt.title('Loss vs. Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Train')
    plt.plot(test_accuracies, label='Validation')
    plt.title('Accuracy vs. Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig('training_curves.png')
    
    return accuracy, cm, class_report

def predict_sequence(model, image_paths, transform):
    """Make a prediction for a new sequence of images"""
    model.eval()
    images = []
    
    # Load and transform each image in the sequence
    for img_path in image_paths:
        img = Image.open(img_path).convert('RGB')
        if transform:
            img = transform(img)
        images.append(img)
    
    # Stack images to create a sequence tensor
    sequence = torch.stack(images).unsqueeze(0).to(DEVICE)
    
    # Make prediction
    with torch.no_grad():
        output = model(sequence)
        prob = torch.nn.functional.softmax(output, dim=1)
        _, predicted = torch.max(output.data, 1)
        
    prediction = predicted.item()
    probabilities = prob[0].cpu().numpy()
    
    # Convert numerical prediction to label
    label = inv_label_map[prediction]
    
    print(f"Predicted traffic: {label}")
    print(f"Probabilities: Low: {probabilities[0]:.4f}, Medium: {probabilities[1]:.4f}, High: {probabilities[2]:.4f}")
    
    return label, probabilities

if __name__ == "__main__":
    # Path to your dataset
    data_dir = "/home/vu-lab03-pc40/dl/all_labeled"
    
    # Load dataset
    print("Loading dataset...")
    train_loader, test_loader = load_dataset(data_dir)
    print(f"Train samples: {len(train_loader.dataset)}, Test samples: {len(test_loader.dataset)}")
    
    # Initialize model
    model = TrafficLSTM(feature_size=512, hidden_size=HIDDEN_SIZE, num_layers=2, num_classes=NUM_CLASSES).to(DEVICE)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Train the model
    print("Starting training...")
    train_losses, test_losses, train_accuracies, test_accuracies = train_model(
        model, train_loader, test_loader, criterion, optimizer, EPOCHS
    )
    
    # Load best model
    model.load_state_dict(torch.load('best_traffic_lstm_model.pth'))
    
    # Evaluate on test set
    print("Evaluating model...")
    accuracy, confusion_mat, class_report = evaluate_model(model, test_loader)
    
    print("\nTraining complete! Model saved as 'best_traffic_lstm_model.pth'")
    
    # Example of how to use the model for prediction
    # Uncomment and customize the following lines to predict on a new sequence
    """
    # Example sequence of 5 consecutive images
    test_sequence = [
        "/home/vu-lab03-pc40/dl/all_labeled/0001_0.jpg",
        "/home/vu-lab03-pc40/dl/all_labeled/0002_0.jpg",
        "/home/vu-lab03-pc40/dl/all_labeled/0003_0.jpg",
        "/home/vu-lab03-pc40/dl/all_labeled/0004_0.jpg",
        "/home/vu-lab03-pc40/dl/all_labeled/0005_0.jpg",
    ]
    
    # Make prediction
    predicted_label, probabilities = predict_sequence(model, test_sequence, transform)
    """