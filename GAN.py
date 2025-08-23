import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# --- Configuration ---
# Define configuration as a class instead of using argparse
class Args:
    def __init__(self):
        # Modified to use test_path as the primary data source
        self.test_path = '/kaggle/input/final-split/dataset_split/test'
       # self.checkpoint_path = '/kaggle/input/all_traffic_gan_epoch_720.pth/pytorch/default/1/all_traffic_gan_epoch_720.pth'
        self.workers = 4
        self.batch_size = 64
        self.image_size = 128
        self.nc = 3  # Number of channels in the training images (3 for RGB)
        self.nz = 100  # Size of the latent z vector (generator input)
        self.ngf = 64  # Size of feature maps in generator
        self.ndf = 64  # Size of feature maps in discriminator
        self.num_epochs = 1000
        self.lr = 0.0002
        self.beta1 = 0.5
        self.ngpu = 1
        self.save_dir = 'gan_results'
        self.seed = 999
        self.class_type = 'all'  # Can be 'low', 'medium', 'high', or 'all'
        self.resume_epoch = 290
        
# Create the args object
args = Args()

# Set random seed for reproducibility
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

# Create output directory
os.makedirs(args.save_dir, exist_ok=True)
os.makedirs(os.path.join(args.save_dir, 'models'), exist_ok=True)
os.makedirs(os.path.join(args.save_dir, 'images'), exist_ok=True)

# --- Device Setup ---
device = torch.device("cuda:0" if (torch.cuda.is_available() and args.ngpu > 0) else "cpu")
print(f"Using device: {device}")

# --- Data Loading and Preprocessing ---
data_transform = transforms.Compose([
    transforms.Resize(args.image_size),
    transforms.CenterCrop(args.image_size),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), # Normalize to [-1, 1]
])

# Function to load specific or all density classes
def load_density_data(root_path, density_class='all'):
    if density_class != 'all':
        # Load only the specified density class
        class_path = os.path.join(root_path, density_class)
        if not os.path.isdir(class_path):
            print(f"Error: Class path '{class_path}' not found.")
            return None
            
        dataset = dset.ImageFolder(root=root_path, 
                                  transform=data_transform,
                                  is_valid_file=lambda x: x.lower().startswith(os.path.join(density_class.lower())))
    else:
        # Load all classes
        dataset = dset.ImageFolder(root=root_path, transform=data_transform)
    
    return dataset

# Load test data based on selected class (using test data instead of train data)
if args.class_type == 'all':
    print(f"Loading all density classes from test set: {args.test_path}")
    dataset = dset.ImageFolder(root=args.test_path, transform=data_transform)
else:
    print(f"Loading {args.class_type} density class from test set: {args.test_path}")
    # For specific class, we need to check if it exists
    class_path = os.path.join(args.test_path, args.class_type)
    if not os.path.isdir(class_path):
        print(f"Error: Class path '{class_path}' not found.")
        exit()
    dataset = dset.ImageFolder(root=args.test_path, transform=data_transform)
    
    # Filter only the selected class
    class_indices = [i for i, (_, class_idx) in enumerate(dataset.samples) 
                    if dataset.classes[class_idx] == args.class_type]
    
    if len(class_indices) == 0:
        print(f"Error: No images found for class '{args.class_type}'")
        exit()
    
    # Use a subset of the dataset containing only selected class
    from torch.utils.data import Subset
    dataset = Subset(dataset, class_indices)

# Create the dataloader
dataloader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, num_workers=args.workers, pin_memory=True)

print(f"Test dataset loaded: {len(dataset)} images found.")
if len(dataset) == 0:
    print(f"Error: No images found in '{args.test_path}'.")
    exit()

# --- Model Definitions ---

# Custom weights initialization called on netG and netD
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

# Generator Code
class Generator(nn.Module):
    def __init__(self, ngpu):
        super(Generator, self).__init__()
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # input is Z, going into a convolution
            nn.ConvTranspose2d( args.nz, args.ngf * 16, 4, 1, 0, bias=False), # Start from 4x4 if image_size=128
            nn.BatchNorm2d(args.ngf * 16),
            nn.ReLU(True),
            # state size. (ngf*16) x 4 x 4
            nn.ConvTranspose2d(args.ngf * 16, args.ngf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(args.ngf * 8),
            nn.ReLU(True),
            # state size. (ngf*8) x 8 x 8
            nn.ConvTranspose2d( args.ngf * 8, args.ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(args.ngf * 4),
            nn.ReLU(True),
            # state size. (ngf*4) x 16 x 16
            nn.ConvTranspose2d( args.ngf * 4, args.ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(args.ngf * 2),
            nn.ReLU(True),
            # state size. (ngf*2) x 32 x 32
            nn.ConvTranspose2d( args.ngf * 2, args.ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(args.ngf),
            nn.ReLU(True),
            # state size. (ngf) x 64 x 64
            nn.ConvTranspose2d( args.ngf, args.nc, 4, 2, 1, bias=False),
            nn.Tanh() # Output range [-1, 1]
            # state size. (nc) x 128 x 128
        )

    def forward(self, input):
        return self.main(input)

# Discriminator Code
class Discriminator(nn.Module):
    def __init__(self, ngpu):
        super(Discriminator, self).__init__()
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # input is (nc) x 128 x 128
            nn.Conv2d(args.nc, args.ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf) x 64 x 64
            nn.Conv2d(args.ndf, args.ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(args.ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf*2) x 32 x 32
            nn.Conv2d(args.ndf * 2, args.ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(args.ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf*4) x 16 x 16
            nn.Conv2d(args.ndf * 4, args.ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(args.ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf*8) x 8 x 8
            nn.Conv2d(args.ndf * 8, args.ndf * 16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(args.ndf * 16),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (ndf*16) x 4 x 4
            nn.Conv2d(args.ndf * 16, 1, 4, 1, 0, bias=False),
            # No sigmoid here, using BCEWithLogitsLoss
            # state size. 1 x 1 x 1
        )

    def forward(self, input):
        return self.main(input)

# --- Model Initialization ---
netG = Generator(args.ngpu).to(device)
netD = Discriminator(args.ngpu).to(device)

# Handle multi-gpu if desired
if (device.type == 'cuda') and (args.ngpu > 1):
    netG = nn.DataParallel(netG, list(range(args.ngpu)))
    netD = nn.DataParallel(netD, list(range(args.ngpu)))

# --- Load Checkpoint for Resuming Training ---
# Initialize variables to store loss history and other saved data
G_losses = []
D_losses = []
start_epoch = 0

# Check if checkpoint exists and load it
if os.path.exists(args.checkpoint_path):
    print(f"Loading checkpoint from {args.checkpoint_path}")
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    
    # Load model state dictionaries
    if isinstance(netG, nn.DataParallel):
        netG.module.load_state_dict({k.replace('module.', ''): v for k, v in checkpoint['netG_state_dict'].items()})
        netD.module.load_state_dict({k.replace('module.', ''): v for k, v in checkpoint['netD_state_dict'].items()})
    else:
        netG.load_state_dict(checkpoint['netG_state_dict'])
        netD.load_state_dict(checkpoint['netD_state_dict'])
    
    # Set starting epoch (continue from where we left off)
    start_epoch = checkpoint.get('epoch', args.resume_epoch - 1) + 1
    print(f"Resuming from epoch {start_epoch}")
    
    # Load optimizer states
    optimizerG = optim.Adam(netG.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    
    if 'optimizerG_state_dict' in checkpoint:
        optimizerG.load_state_dict(checkpoint['optimizerG_state_dict'])
    if 'optimizerD_state_dict' in checkpoint:
        optimizerD.load_state_dict(checkpoint['optimizerD_state_dict'])
    
    # Load loss history if available
    if 'G_losses' in checkpoint:
        G_losses = checkpoint['G_losses']
    if 'D_losses' in checkpoint:
        D_losses = checkpoint['D_losses']
        
    # Load fixed noise for visualization consistency
    if 'fixed_noise' in checkpoint:
        fixed_noise = checkpoint['fixed_noise']
    else:
        fixed_noise = torch.randn(8, args.nz, 1, 1, device=device)
    
    print("Checkpoint loaded successfully!")
else:
    print(f"No checkpoint found at {args.checkpoint_path}. Starting from scratch.")
    # Apply the weights_init function to randomly initialize all weights
    netG.apply(weights_init)
    netD.apply(weights_init)
    
    # Setup Adam optimizers for both G and D
    optimizerD = optim.Adam(netD.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    
    # Create batch of latent vectors for visualization
    fixed_noise = torch.randn(8, args.nz, 1, 1, device=device)

# Print the models
print("--- Generator ---")
print(netG)
print("\n--- Discriminator ---")
print(netD)

# --- Loss Function ---
criterion = nn.BCEWithLogitsLoss() # More numerically stable than BCELoss + Sigmoid

# Establish convention for real and fake labels during training
real_label = 1.
fake_label = 0.

# --- Training Loop ---
print(f"\nStarting Training Loop for {args.class_type} density class from epoch {start_epoch} (using test dataset)...")
img_list = []
iters = 0  # Will be incremented during training

for epoch in range(start_epoch, args.num_epochs):
    for i, data in enumerate(dataloader, 0):
        ############################
        # (1) Update D network: maximize log(D(x)) + log(1 - D(G(z)))
        ###########################
        ## Train with all-real batch
        netD.zero_grad()
        # Format batch
        real_cpu = data[0].to(device) if isinstance(data, list) else data.to(device)
        b_size = real_cpu.size(0)
        label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
        # Forward pass real batch through D
        output = netD(real_cpu).view(-1)
        # Calculate loss on all-real batch
        errD_real = criterion(output, label)
        # Calculate gradients for D in backward pass
        errD_real.backward()
        D_x = output.mean().item()

        ## Train with all-fake batch
        # Generate batch of latent vectors
        noise = torch.randn(b_size, args.nz, 1, 1, device=device)
        # Generate fake image batch with G
        fake = netG(noise)
        label.fill_(fake_label)
        # Classify all fake batch with D
        # Need to detach fake images from Generator's graph to prevent gradients flowing back to G during D update
        output = netD(fake.detach()).view(-1)
        # Calculate D's loss on the all-fake batch
        errD_fake = criterion(output, label)
        # Calculate the gradients for this batch
        errD_fake.backward()
        D_G_z1 = output.mean().item()
        # Add the gradients from the all-real and all-fake batches
        errD = errD_real + errD_fake
        # Update D
        optimizerD.step()

        ############################
        # (2) Update G network: maximize log(D(G(z)))
        ###########################
        netG.zero_grad()
        label.fill_(real_label)  # fake labels are real for generator cost
        # Since we just updated D, perform another forward pass of all-fake batch through D
        output = netD(fake).view(-1)
        # Calculate G's loss based on this output
        errG = criterion(output, label)
        # Calculate gradients for G
        errG.backward()
        D_G_z2 = output.mean().item()
        # Update G
        optimizerG.step()

        # --- Output Training Stats ---
        if i % 50 == 0:
            print(f'[{epoch+1}/{args.num_epochs}][{i}/{len(dataloader)}] '
                  f'Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} '
                  f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f} / {D_G_z2:.4f}')

        # Save Losses for plotting later
        G_losses.append(errG.item())
        D_losses.append(errD.item())

        # --- Checkpoint and Save Sample Images ---
        # Check how the generator is doing by saving G's output on fixed_noise
        if (iters % 200 == 0) or ((epoch == args.num_epochs-1) and (i == len(dataloader)-1)):
            with torch.no_grad():
                fake_samples = netG(fixed_noise).detach().cpu()
            # Save grid image
            vutils.save_image(fake_samples,
                    f'{args.save_dir}/images/{args.class_type}_fake_samples_epoch_{epoch+1}_iter_{iters}.png',
                    normalize=True, nrow=4) # Use nrow=4 for 2x4 grid

        iters += 1

    # Save model checkpoint every few epochs
    if (epoch + 1) % 10 == 0 or epoch == args.num_epochs - 1:
         torch.save({
                'epoch': epoch,
                'netG_state_dict': netG.state_dict(),
                'netD_state_dict': netD.state_dict(),
                'optimizerG_state_dict': optimizerG.state_dict(),
                'optimizerD_state_dict': optimizerD.state_dict(),
                'G_losses': G_losses,
                'D_losses': D_losses,
                'fixed_noise': fixed_noise,
                'args': args
            }, f'{args.save_dir}/models/{args.class_type}_traffic_gan_epoch_{epoch+1}.pth')

print("Training Finished.")

# --- Generate and Display Final Images ---
print("\nGenerating final sample images...")

# Load the latest generator model
checkpoint_path = f'{args.save_dir}/models/{args.class_type}_traffic_gan_epoch_{args.num_epochs}.pth'
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # Create a new instance and load state dict carefully
    final_netG = Generator(args.ngpu).to(device)
    # Adjust for DataParallel wrapper if it was used during training
    if isinstance(netG, nn.DataParallel):
         final_netG.load_state_dict({k.replace('module.',''): v for k, v in checkpoint['netG_state_dict'].items()})
    else:
         final_netG.load_state_dict(checkpoint['netG_state_dict'])
    final_netG.eval() # Set generator to evaluation mode
    print(f"Loaded generator model from: {checkpoint_path}")
else:
    print("No trained model checkpoint found. Displaying image from last training iteration.")
    final_netG = netG
    final_netG.eval() # Set generator to evaluation mode

# Generate multiple sample images to show variety
num_samples = 16
generate_noise = torch.randn(num_samples, args.nz, 1, 1, device=device)

with torch.no_grad():
    final_images_tensor = final_netG(generate_noise).detach().cpu()

# --- Display the Images ---
plt.figure(figsize=(16, 8))
plt.axis("off")
plt.title(f"Generated {args.class_type.capitalize()} Traffic Scenes (Epoch {args.num_epochs})")

# Denormalize and display
img_grid = vutils.make_grid(final_images_tensor, padding=2, normalize=True, nrow=8)
img_to_display = np.transpose(img_grid, (1, 2, 0))

plt.imshow(img_to_display)
plt.savefig(f'{args.save_dir}/{args.class_type}_final_generated_grid.png', dpi=300, bbox_inches='tight')
# plt.show()  # Uncomment to display directly

# Optionally save individual high-quality images
for i in range(num_samples):
    single_img = final_images_tensor[i:i+1]
    vutils.save_image(single_img, 
                     f'{args.save_dir}/images/{args.class_type}_final_gen_img_{i+1}.png', 
                     normalize=True, nrow=1)

print(f"Final high-quality images saved to: {args.save_dir}/images/")

# --- Plot Training Losses ---
plt.figure(figsize=(10,5))
plt.title(f"Generator and Discriminator Loss During Training ({args.class_type})")
plt.plot(G_losses,label="G")
plt.plot(D_losses,label="D")
plt.xlabel("iterations")
plt.ylabel("Loss")
plt.legend()
loss_plot_path = f'{args.save_dir}/{args.class_type}_loss_plot.png'
plt.savefig(loss_plot_path)
print(f"Loss plot saved to: {loss_plot_path}")

# Optional: Print training summary
print(f"\nTraining Summary for {args.class_type} density traffic GAN:")
print(f"- Dataset: {len(dataset)} images from test set")
print(f"- Training epochs: {args.num_epochs} (resumed from epoch {start_epoch})")
print(f"- Final Generator loss: {G_losses[-1]:.4f}")
print(f"- Final Discriminator loss: {D_losses[-1]:.4f}")
print(f"- Generated images saved to: {args.save_dir}/images/")
print(f"- Model checkpoints saved to: {args.save_dir}/models/")