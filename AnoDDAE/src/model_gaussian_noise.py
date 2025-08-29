import torch
import torch.nn as nn
import math
import numpy as np
from torch.optim import Adam
from torch.utils.data import DataLoader
from .utils import evaluate_anomaly_detection
import wandb
import os
from sklearn.neighbors import NearestNeighbors
class DiffusionDenoiser(nn.Module):
    def __init__(self, input_dim, hidden_dims=[1024], time_emb_dim=16, activation='lrelu', time_emb_type='sinusoidal'):
        super(DiffusionDenoiser, self).__init__()
        # Timestep embedding: learnable or sinusoidal
        if time_emb_type == 'learnable':
            self.timestep_embedding = nn.Linear(1, time_emb_dim)
        elif time_emb_type == 'sinusoidal':
            self.timestep_embedding = self.sine_cosine_transform_timesteps
        else:
            raise ValueError(f"Invalid time_embedding: {time_emb_type}")

        # Network architecture
        self.time_emb_dim = time_emb_dim
        self.time_emb_type = time_emb_type

        # Main network
        layers = []

        # case when timestep embedding are not used
        if time_emb_dim > 0:
            prev_dim = input_dim + time_emb_dim
        else:
            prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'sigmoid':
                layers.append(nn.Sigmoid())
            elif activation == 'tanh':
                layers.append(nn.Tanh())
            elif activation == 'lrelu':
                layers.append(nn.LeakyReLU())            
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, input_dim))  # Predict noise
        self.network = nn.Sequential(*layers)

    def forward(self, x, t):
        # Embed t
        if self.time_emb_type == 'learnable':
            t = t.unsqueeze(1)  # Ensure t has shape (batch_size, 1)
        t_embedded = self.timestep_embedding(t)  # Shape: (batch_size, embed_dim)
        
        # Concatenate x and embedded t
        if self.time_emb_dim > 0:
            x = torch.cat([x, t_embedded], dim=1)  # Shape: (batch_size, input_dim + embed_dim)

        # Pass through the network
        return self.network(x)  # Predict noise
    
    # define sinusodial time step embedding
    def sine_cosine_transform_timesteps(self, timesteps, max_period=10000):
        
        # dimension of output
        dim_out = self.time_emb_dim

        # half output dimension
        half_dim_out = dim_out // 2

        # determine tensor of frequencies
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half_dim_out, dtype=torch.float32) / half_dim_out)

        # push to compute device
        freqs = freqs.to(device=timesteps.device)

        # create timestep vs. frequency grid
        args = timesteps[:, None].float() * freqs[None]

        # creating the time embedding
        time_embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

        # case: odd output dimension
        if dim_out % 2:
            # append additional dimension
            time_embedding = torch.cat([time_embedding, torch.zeros_like(time_embedding[:, :1])], dim=-1)

        # return timestep embedding
        return time_embedding    
    
# Forward Diffusion Scheduler
class NoiseScheduler:
    """
    A class to handle the forward diffusion process in a diffusion model.
    This class initializes the noise schedule and provides methods to sample from the forward diffusion process.
    """
    def __init__(self, num_timesteps, device, beta_start=0.01, beta_end=1.0, scheduler='linear',no_annealing=False):
        self.num_timesteps = num_timesteps
        self.device = device
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.no_annealing = no_annealing

        # initialize beta and alpha values
        self.noise_schedule = self.init_scheduler(scheduler=scheduler).to(device)

    def q_sample(self, x_0, t):
        noise = torch.randn_like(x_0)
        beta_t = self.noise_schedule[t]
        beta_t = beta_t.unsqueeze(-1)  # Add this line
        x_t = x_0 + noise * beta_t
        return x_t, noise
    def get_sigma(self, t):
        beta_t = self.noise_schedule[t]
        if self.no_annealing:
            return self.beta_end
        return beta_t  # Add this line
    
    def init_scheduler(self, scheduler):
        """
        Initialize the scheduler.
        
        Parameters:
            scheduler (str): Name of the scheduler.
            
        Returns:
            callable: Scheduler function.
        """
        if scheduler == 'linear':
            return self.linear_noise_schedule(timesteps=self.num_timesteps, beta_start=self.beta_start, beta_end=self.beta_end)
        elif scheduler == 'quadratic':
            return self.quadratic_noise_schedule(timesteps=self.num_timesteps, beta_start=self.beta_start, beta_end=self.beta_end)
        elif scheduler == 'cosine':
            return self.cosine_noise_schedule(timesteps=self.num_timesteps)
        elif scheduler == 'sigmoid':
            return self.sigmoid_noise_schedule(timesteps=self.num_timesteps, beta_start=self.beta_start, beta_end=self.beta_end)
        elif scheduler == 'exponential':
            return self.exponential_noise_schedule(timesteps=self.num_timesteps, beta_start=self.beta_start, beta_end=self.beta_end)
        else:
            raise ValueError(f"Invalid scheduler: {scheduler}")
            
    def linear_noise_schedule(self, timesteps, beta_start=0.0001, beta_end=0.02):
        """
        Generates a linear noise schedule.
        
        Parameters:
            timesteps (int): Total number of timesteps.
            beta_start (float): Initial beta value.
            beta_end (float): Final beta value.
            
        Returns:
            np.ndarray: Array of beta values for each timestep.
        """
        if self.no_annealing:
            return torch.ones(timesteps) * beta_end
        # return torch.linspace(beta_start, beta_end, timesteps)
        return torch.linspace(beta_end, beta_start, timesteps)
    
    def quadratic_noise_schedule(self, timesteps, beta_start=0.0001, beta_end=0.02):
        """
        Generates a quadratic noise schedule.
        
        Parameters:
            timesteps (int): Total number of timesteps.
            beta_start (float): Initial beta value.
            beta_end (float): Final beta value.
            
        Returns:
            np.ndarray: Array of beta values for each timestep.
        """
        return torch.linspace(beta_start**0.5, beta_end**0.5, timesteps) ** 2
    
    def cosine_noise_schedule(self, timesteps, s=0.008):
        """
        Generates a cosine noise schedule.
        
        Parameters:
            timesteps (int): Total number of timesteps.
            s (float): Small offset to prevent division by zero.
            
        Returns:
            np.ndarray: Array of alpha_bar values for each timestep.
        """
        steps = torch.arange(timesteps + 1)
        f = lambda t: torch.cos((t / timesteps + s) / (1 + s) * torch.pi / 2) ** 2
        alphas_bar = f(steps) / f(torch.zeros(1))
        return alphas_bar[:-1]

    def sigmoid_noise_schedule(self, timesteps, beta_start=0.0001, beta_end=0.02):
        """
        Generates a sigmoid noise schedule.
        
        Parameters:
            timesteps (int): Total number of timesteps.
            beta_start (float): Initial beta value.
            beta_end (float): Final beta value.
            
        Returns:
            np.ndarray: Array of beta values for each timestep.
        """
        betas = torch.linspace(-6, 6, timesteps)
        # betas = 1 / (1 + np.exp(-betas))
        betas = torch.sigmoid(betas) * (beta_end - beta_start) + beta_start
        return betas
    
    def exponential_noise_schedule(self, timesteps, beta_start=0.0001, beta_end=0.02):
        """
        Generates an exponential noise schedule.
        
        Parameters:
            timesteps (int): Total number of timesteps.
            beta_start (float): Initial beta value.
            beta_end (float): Final beta value.
            
        Returns:
            np.ndarray: Array of beta values for each timestep.
        """
        return torch.logspace(torch.log10(torch.tensor(beta_start)),
                                torch.log10(torch.tensor(beta_end)),
                                timesteps)

class GDAE:
    """
    Easy wrapper for diffusion denoising autoencoder.
    Combines DiffusionDenoiser (network) and DiffusionScheduler (noise injection).
    Provides fit and predict methods.
    """
    def __init__(
            self, 
            # Denoiser parameters
            input_dim,            
            hidden_dim=[64, 64], 
            activation='lrelu', 
            # Diffusion parameters
            num_timesteps=100, 
            beta_start=1e-4,
            beta_end=0.02,
            scheduler='linear',
            # Time embedding parameters
            time_emb_dim=4, 
            time_emb_type='sinusoidal', 
            # training parameters
            epochs=100,
            batch_size=64,
            learning_rate=1e-3,
            device=None,
            eval_epochs=None,
            no_annealing=False,
            point_selection="random"
        ):
        self.input_dim = input_dim
        self.T = num_timesteps
        self.device = device if device else torch.device("cpu")
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.eval_epochs = eval_epochs if eval_epochs is not None else epochs
        self.time_emb_dim = time_emb_dim
        self.no_annealing = no_annealing
        self.point_selection = point_selection

        # Denoiser network
        self.denoiser = DiffusionDenoiser(
            input_dim=input_dim, 
            hidden_dims=hidden_dim, 
            time_emb_dim=time_emb_dim,
            time_emb_type=time_emb_type,
            activation=activation
        ).to(self.device)

        # Diffusion scheduler
        self.scheduler = NoiseScheduler(
            num_timesteps=num_timesteps, 
            device=self.device,
            beta_start=beta_start,
            beta_end=beta_end,
            scheduler=scheduler,
            no_annealing = no_annealing,
        )
        
    def select_low_knn_density_points(self, X_train_fold, is_low,k=10):
        """
        Select points with low KNN density from the training set.
        
        Args:
            X_train_fold: Training data array
            k: Number of nearest neighbors for density calculation
        
        Returns:
            indices: Indices of selected low-density points
            samples: The actual selected samples
        """
        n_samples = min(len(X_train_fold) // 5, 1000)
        
        # Fit KNN model
        knn = NearestNeighbors(n_neighbors=k+1)  # +1 because first neighbor is the point itself
        knn.fit(X_train_fold)
        
        # Calculate distances to k nearest neighbors for each point
        distances, _ = knn.kneighbors(X_train_fold)
        
        # Calculate density as inverse of mean distance to k nearest neighbors
        # Skip the first distance (distance to self = 0)
        mean_distances = np.mean(distances[:, 1:], axis=1)
        
        # Points with higher mean distances have lower density
        # Select indices of points with highest mean distances (lowest density)
        if is_low:
            low_density_indices = np.argsort(mean_distances)[-n_samples:]
        else:
            low_density_indices = np.argsort(mean_distances)[:n_samples]
        return low_density_indices

    def fit(self, x_train, x_test, y_train=None, y_test=None, name="None"):
        """
        Fit the diffusion denoising autoencoder to the training data.
        Args:
            x_train (torch.Tensor): Training data tensor of shape (num_samples, input_dim).
            y_train (torch.Tensor, optional): Labels for training data (not used in unsupervised setting).
        """
        optimizer = Adam(self.denoiser.parameters(), lr=self.learning_rate)
        dataloader = DataLoader(x_train, batch_size=self.batch_size, shuffle=True)
        wandb.login(key=os.environ.get("WANDB_API_KEY"), relogin=True)
        
        run = wandb.init(
            project="DAE decrease noise",    # Specify your project
            config={                         # Track hyperparameters and metadata
                "time_embedding":self.time_emb_dim,
                "Annealing": not self.no_annealing,
                "time_step": self.T
            },
            name=f"{name}"
        )
        if self.point_selection == "random":
            random_indices = np.random.choice(len(x_train), size=min(1000,len(x_train)-2), replace=False)
        elif self.point_selection == "low":
            random_indices = self.select_low_knn_density_points(x_train,True)
        else:
            random_indices = self.select_low_knn_density_points(x_train,False)
        random_samples = x_train[random_indices].to(self.device)
        random_size = random_samples.size(0)
        
        # Existing metrics (normal)
        angular_dispersion_list = []
        mean_cosine_sim_list = []
        std_cosine_sim_list = []
        mean_angle_diff_list = []
        std_angle_diff_list = []
        euclidean_distance_list = []
        mean_euclidean_distance_list = []
        std_euclidean_distance_list = []
        mean_angle_from_mean_list = []
        std_angle_from_mean_list = []
        
        # New metrics for perturbed
        angular_dispersion_perturbed_list = []
        mean_cosine_sim_perturbed_list = []
        std_cosine_sim_perturbed_list = []
        mean_angle_diff_perturbed_list = []
        std_angle_diff_perturbed_list = []
        euclidean_distance_perturbed_list = []
        mean_euclidean_distance_perturbed_list = []
        std_euclidean_distance_perturbed_list = []
        mean_angle_from_mean_perturbed_list = []
        std_angle_from_mean_perturbed_list = []
        
        # Raw metrics without means (normal)
        cosine_sim_raw_list = []
        angle_diff_raw_list = []
        angle_from_mean_raw_list = []
        
        # Raw metrics without means (perturbed)
        cosine_sim_perturbed_raw_list = []
        angle_diff_perturbed_raw_list = []
        angle_from_mean_perturbed_raw_list = []
        
        prev_diff = None
        prev_diff_perturbed = None
        number_of_samples = 10

        for epoch in range(self.epochs):
            self.denoiser.train()
            total_loss = 0
            val_loss = 0
            current_t = min(int(self.T * (epoch + 1) / self.epochs),self.T - 1)
            # Start with smaller timesteps and gradually increase the range
            
            for x_0 in dataloader:
                x_0 = x_0.to(self.device)
                batch_size = x_0.size(0)
                # t = torch.randint(1, max_t + 1, (batch_size,), device=self.device).long()
                t = torch.full((batch_size,), int(current_t), device=self.device).long()
                x_t, noise = self.scheduler.q_sample(x_0, t)
                x_0_hat = self.denoiser(x_t, t.float())
                loss = nn.MSELoss()(x_0_hat, x_0)
                total_loss += loss.item()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            # Log statistics for the epoch
            loss = total_loss / len(dataloader)

            # evaluate model
            if (epoch + 1) % self.eval_epochs == 0:
                anomaly_scores = self.predict(x_test, y_test)
                metrics = evaluate_anomaly_detection(anomaly_scores, y_test)
                # metrics = {**exp_run_statistics, **metrics}
                print(f"Epoch {epoch+1}/{self.epochs}, Loss: {loss:.4f} | PR-AUC: {metrics['PR-AUC']:.4f}, ROC-AUC: {metrics['ROC-AUC']:.4f}")
                
            self.denoiser.eval()    
            with torch.no_grad():
                for x_0 in dataloader:
                    x_0 = x_0.to(self.device)
                    batch_size = x_0.size(0)
                    # t = torch.randint(1, max_t + 1, (batch_size,), device=self.device).long()
                    t = torch.full((batch_size,), int(current_t), device=self.device).long()
                    
                    x_t, noise = self.scheduler.q_sample(x_0, t)
                    x_0_hat = self.denoiser(x_t, t.float())
                    loss = nn.MSELoss()(x_0_hat, x_0)
                    val_loss += loss.item()
                
            
            with torch.no_grad():
                current_t = min(int(self.T * (epoch + 1) / self.epochs),self.T - 1)
                # t = torch.randint(1, self.T, (random_size,), device=self.device).long()
                t = torch.full((random_size,), int(current_t), device=self.device).long()
                # Forward process: Sample x_t and noise
                x_t, noise = self.scheduler.q_sample(random_samples, t)
                # Predict noise
                x_0_hat = self.denoiser(random_samples, t.float())
                x_0_hat_perturb = self.denoiser(x_t, t.float())
                current_diff = random_samples - x_0_hat  # Shape: [random_size, input_dim]
                current_diff_perturbed = random_samples - x_0_hat_perturb
                
                # === NORMAL METRICS ===
                # Calculate high-dimensional Euclidean distances
                euclidean_distances = torch.norm(current_diff, p=2, dim=1)  # L2 norm for each sample
                euclidean_distance_list.extend(euclidean_distances.cpu().numpy().tolist())
                
                # Track Euclidean distance statistics
                mean_euclidean_distance_list.append(torch.mean(euclidean_distances).item())
                std_euclidean_distance_list.append(torch.std(euclidean_distances).item())
                
                # Maintain window size for Euclidean distances
                if len(euclidean_distance_list) > number_of_samples * random_size:
                    euclidean_distance_list = euclidean_distance_list[random_size:]
                if len(mean_euclidean_distance_list) > number_of_samples:
                    mean_euclidean_distance_list = mean_euclidean_distance_list[1:]
                    std_euclidean_distance_list = std_euclidean_distance_list[1:]
                
                # Calculate mean angle from mean direction (for current differences)
                current_diff_normalized = torch.nn.functional.normalize(current_diff, p=2, dim=1)
                mean_direction = torch.mean(current_diff_normalized, dim=0)
                mean_direction_normalized = torch.nn.functional.normalize(mean_direction.unsqueeze(0), p=2, dim=1)
                
                # Calculate angles from mean direction for each vector
                angles_from_mean = []
                for i in range(current_diff.shape[0]):
                    cos_sim_mean = torch.nn.functional.cosine_similarity(
                        current_diff_normalized[i].unsqueeze(0),
                        mean_direction_normalized,
                        dim=1
                    ).item()
                    angle_from_mean = np.arccos(np.clip(cos_sim_mean, -1, 1)) * 180 / np.pi
                    angles_from_mean.append(angle_from_mean)
                
                # Store raw angles from mean (normal)
                angle_from_mean_raw_list.extend(angles_from_mean)
                if len(angle_from_mean_raw_list) > number_of_samples * random_size:
                    angle_from_mean_raw_list = angle_from_mean_raw_list[random_size:]
                
                # Track mean angle from mean direction statistics
                mean_angle_from_mean_list.append(np.mean(angles_from_mean))
                std_angle_from_mean_list.append(np.std(angles_from_mean))
                
                # Maintain window size for angle from mean
                if len(mean_angle_from_mean_list) > number_of_samples:
                    mean_angle_from_mean_list = mean_angle_from_mean_list[1:]
                    std_angle_from_mean_list = std_angle_from_mean_list[1:]
                
                # === PERTURBED METRICS ===
                # Calculate high-dimensional Euclidean distances for perturbed
                euclidean_distances_perturbed = torch.norm(current_diff_perturbed, p=2, dim=1)
                euclidean_distance_perturbed_list.extend(euclidean_distances_perturbed.cpu().numpy().tolist())
                
                # Track Euclidean distance statistics for perturbed
                mean_euclidean_distance_perturbed_list.append(torch.mean(euclidean_distances_perturbed).item())
                std_euclidean_distance_perturbed_list.append(torch.std(euclidean_distances_perturbed).item())
                
                # Maintain window size for Euclidean distances (perturbed)
                if len(euclidean_distance_perturbed_list) > number_of_samples * random_size:
                    euclidean_distance_perturbed_list = euclidean_distance_perturbed_list[random_size:]
                if len(mean_euclidean_distance_perturbed_list) > number_of_samples:
                    mean_euclidean_distance_perturbed_list = mean_euclidean_distance_perturbed_list[1:]
                    std_euclidean_distance_perturbed_list = std_euclidean_distance_perturbed_list[1:]
                
                # Calculate mean angle from mean direction (for perturbed differences)
                current_diff_perturbed_normalized = torch.nn.functional.normalize(current_diff_perturbed, p=2, dim=1)
                mean_direction_perturbed = torch.mean(current_diff_perturbed_normalized, dim=0)
                mean_direction_perturbed_normalized = torch.nn.functional.normalize(mean_direction_perturbed.unsqueeze(0), p=2, dim=1)
                
                # Calculate angles from mean direction for each vector (perturbed)
                angles_from_mean_perturbed = []
                for i in range(current_diff_perturbed.shape[0]):
                    cos_sim_mean_perturbed = torch.nn.functional.cosine_similarity(
                        current_diff_perturbed_normalized[i].unsqueeze(0),
                        mean_direction_perturbed_normalized,
                        dim=1
                    ).item()
                    angle_from_mean_perturbed = np.arccos(np.clip(cos_sim_mean_perturbed, -1, 1)) * 180 / np.pi
                    angles_from_mean_perturbed.append(angle_from_mean_perturbed)
                
                # Store raw angles from mean (perturbed)
                angle_from_mean_perturbed_raw_list.extend(angles_from_mean_perturbed)
                if len(angle_from_mean_perturbed_raw_list) > number_of_samples * random_size:
                    angle_from_mean_perturbed_raw_list = angle_from_mean_perturbed_raw_list[random_size:]
                
                # Track mean angle from mean direction statistics (perturbed)
                mean_angle_from_mean_perturbed_list.append(np.mean(angles_from_mean_perturbed))
                std_angle_from_mean_perturbed_list.append(np.std(angles_from_mean_perturbed))
                
                # Maintain window size for angle from mean (perturbed)
                if len(mean_angle_from_mean_perturbed_list) > number_of_samples:
                    mean_angle_from_mean_perturbed_list = mean_angle_from_mean_perturbed_list[1:]
                    std_angle_from_mean_perturbed_list = std_angle_from_mean_perturbed_list[1:]
                
                # === TEMPORAL COMPARISON METRICS ===
                # Calculate cosine similarities between consecutive difference vectors (NORMAL)
                if prev_diff is not None:
                    cosine_similarities = []
                    angle_differences = []
                    
                    for i in range(current_diff.shape[0]):
                        # Cosine similarity
                        cos_sim = torch.nn.functional.cosine_similarity(
                            prev_diff[i].unsqueeze(0), 
                            current_diff[i].unsqueeze(0), 
                            dim=1
                        ).item()
                        cosine_similarities.append(cos_sim)
                        
                        # Angle difference (in degrees)
                        angle_diff = np.arccos(np.clip(cos_sim, -1, 1)) * 180 / np.pi
                        angle_differences.append(angle_diff)
                    
                    # Store raw cosine similarities and angle differences (normal)
                    cosine_sim_raw_list.extend(cosine_similarities)
                    angle_diff_raw_list.extend(angle_differences)
                    if len(cosine_sim_raw_list) > number_of_samples * random_size:
                        cosine_sim_raw_list = cosine_sim_raw_list[random_size:]
                        angle_diff_raw_list = angle_diff_raw_list[random_size:]
                    
                    # Track cosine similarity statistics
                    mean_cosine_sim_list.append(np.mean(cosine_similarities))
                    std_cosine_sim_list.append(np.std(cosine_similarities))
                    mean_angle_diff_list.append(np.mean(angle_differences))
                    std_angle_diff_list.append(np.std(angle_differences))
                    
                    # Maintain window size
                    if len(mean_cosine_sim_list) > number_of_samples:
                        mean_cosine_sim_list = mean_cosine_sim_list[1:]
                        std_cosine_sim_list = std_cosine_sim_list[1:]
                        mean_angle_diff_list = mean_angle_diff_list[1:]
                        std_angle_diff_list = std_angle_diff_list[1:]

                    # Calculate angular dispersion
                    angular_dispersion = np.std(angles_from_mean)
                    angular_dispersion_list.append(angular_dispersion)
                    
                    if len(angular_dispersion_list) > number_of_samples:
                        angular_dispersion_list = angular_dispersion_list[1:]
                
                # Calculate cosine similarities between consecutive difference vectors (PERTURBED)
                if prev_diff_perturbed is not None:
                    cosine_similarities_perturbed = []
                    angle_differences_perturbed = []
                    
                    for i in range(current_diff_perturbed.shape[0]):
                        # Cosine similarity
                        cos_sim_perturbed = torch.nn.functional.cosine_similarity(
                            prev_diff_perturbed[i].unsqueeze(0), 
                            current_diff_perturbed[i].unsqueeze(0), 
                            dim=1
                        ).item()
                        cosine_similarities_perturbed.append(cos_sim_perturbed)
                        
                        # Angle difference (in degrees)
                        angle_diff_perturbed = np.arccos(np.clip(cos_sim_perturbed, -1, 1)) * 180 / np.pi
                        angle_differences_perturbed.append(angle_diff_perturbed)
                    
                    # Store raw cosine similarities and angle differences (perturbed)
                    cosine_sim_perturbed_raw_list.extend(cosine_similarities_perturbed)
                    angle_diff_perturbed_raw_list.extend(angle_differences_perturbed)
                    if len(cosine_sim_perturbed_raw_list) > number_of_samples * random_size:
                        cosine_sim_perturbed_raw_list = cosine_sim_perturbed_raw_list[random_size:]
                        angle_diff_perturbed_raw_list = angle_diff_perturbed_raw_list[random_size:]
                    
                    # Track cosine similarity statistics (perturbed)
                    mean_cosine_sim_perturbed_list.append(np.mean(cosine_similarities_perturbed))
                    std_cosine_sim_perturbed_list.append(np.std(cosine_similarities_perturbed))
                    mean_angle_diff_perturbed_list.append(np.mean(angle_differences_perturbed))
                    std_angle_diff_perturbed_list.append(np.std(angle_differences_perturbed))
                    
                    # Maintain window size (perturbed)
                    if len(mean_cosine_sim_perturbed_list) > number_of_samples:
                        mean_cosine_sim_perturbed_list = mean_cosine_sim_perturbed_list[1:]
                        std_cosine_sim_perturbed_list = std_cosine_sim_perturbed_list[1:]
                        mean_angle_diff_perturbed_list = mean_angle_diff_perturbed_list[1:]
                        std_angle_diff_perturbed_list = std_angle_diff_perturbed_list[1:]

                    # Calculate angular dispersion (perturbed)
                    angular_dispersion_perturbed = np.std(angles_from_mean_perturbed)
                    angular_dispersion_perturbed_list.append(angular_dispersion_perturbed)
                    
                    if len(angular_dispersion_perturbed_list) > number_of_samples:
                        angular_dispersion_perturbed_list = angular_dispersion_perturbed_list[1:]

                    # Log metrics when we have enough samples
                    if (len(mean_cosine_sim_list) >= number_of_samples and 
                        len(angular_dispersion_list) >= number_of_samples and
                        len(mean_euclidean_distance_list) >= number_of_samples and
                        len(mean_angle_from_mean_list) >= number_of_samples and
                        len(mean_cosine_sim_perturbed_list) >= number_of_samples and 
                        len(angular_dispersion_perturbed_list) >= number_of_samples and
                        len(mean_euclidean_distance_perturbed_list) >= number_of_samples and
                        len(mean_angle_from_mean_perturbed_list) >= number_of_samples):
                        
                        wandb.log({
                            # === NORMAL METRICS ===
                            # Existing direction change metrics
                            "direction_change/mean_cosine_similarity": np.mean(mean_cosine_sim_list),
                            "direction_change/std_cosine_similarity": np.mean(std_cosine_sim_list),
                            "direction_change/mean_angle_difference": np.mean(mean_angle_diff_list),
                            "direction_change/std_angle_difference": np.mean(std_angle_diff_list),
                            "direction_change/angular_dispersion": np.mean(angular_dispersion_list),
                            "direction_change/std_angular_dispersion": np.std(angular_dispersion_list),
                            
                            # High-dimensional Euclidean distance metrics
                            "euclidean_distance/mean_distance": np.mean(mean_euclidean_distance_list),
                            "euclidean_distance/std_distance": np.mean(std_euclidean_distance_list),
                            "euclidean_distance/overall_mean_distance": np.mean(euclidean_distance_list[-number_of_samples * random_size:]),
                            "euclidean_distance/overall_std_distance": np.std(euclidean_distance_list[-number_of_samples * random_size:]),
                            
                            # Mean angle from mean direction metrics
                            "angle_from_mean/mean_angle": np.mean(mean_angle_from_mean_list),
                            "angle_from_mean/std_angle": np.mean(std_angle_from_mean_list),
                            "angle_from_mean/current_mean_angle": angles_from_mean and np.mean(angles_from_mean) or 0,
                            "angle_from_mean/current_std_angle": angles_from_mean and np.std(angles_from_mean) or 0,
                            
                            # Raw metrics without means (normal)
                            "raw_metrics/cosine_sim_overall_mean": np.mean(cosine_sim_raw_list),
                            "raw_metrics/cosine_sim_overall_std": np.std(cosine_sim_raw_list),
                            "raw_metrics/angle_diff_overall_mean": np.mean(angle_diff_raw_list),
                            "raw_metrics/angle_diff_overall_std": np.std(angle_diff_raw_list),
                            "raw_metrics/angle_from_mean_overall_mean": np.mean(angle_from_mean_raw_list),
                            "raw_metrics/angle_from_mean_overall_std": np.std(angle_from_mean_raw_list),
                            
                            # === PERTURBED METRICS ===
                            # Perturbed direction change metrics
                            "direction_change_perturbed/mean_cosine_similarity": np.mean(mean_cosine_sim_perturbed_list),
                            "direction_change_perturbed/std_cosine_similarity": np.mean(std_cosine_sim_perturbed_list),
                            "direction_change_perturbed/mean_angle_difference": np.mean(mean_angle_diff_perturbed_list),
                            "direction_change_perturbed/std_angle_difference": np.mean(std_angle_diff_perturbed_list),
                            "direction_change_perturbed/angular_dispersion": np.mean(angular_dispersion_perturbed_list),
                            "direction_change_perturbed/std_angular_dispersion": np.std(angular_dispersion_perturbed_list),
                            
                            # Perturbed high-dimensional Euclidean distance metrics
                            "euclidean_distance_perturbed/mean_distance": np.mean(mean_euclidean_distance_perturbed_list),
                            "euclidean_distance_perturbed/std_distance": np.mean(std_euclidean_distance_perturbed_list),
                            "euclidean_distance_perturbed/overall_mean_distance": np.mean(euclidean_distance_perturbed_list[-number_of_samples * random_size:]),
                            "euclidean_distance_perturbed/overall_std_distance": np.std(euclidean_distance_perturbed_list[-number_of_samples * random_size:]),
                            
                            # Perturbed mean angle from mean direction metrics
                            "angle_from_mean_perturbed/mean_angle": np.mean(mean_angle_from_mean_perturbed_list),
                            "angle_from_mean_perturbed/std_angle": np.mean(std_angle_from_mean_perturbed_list),
                            "angle_from_mean_perturbed/current_mean_angle": angles_from_mean_perturbed and np.mean(angles_from_mean_perturbed) or 0,
                            "angle_from_mean_perturbed/current_std_angle": angles_from_mean_perturbed and np.std(angles_from_mean_perturbed) or 0,
                            
                            # Raw metrics without means (perturbed)
                            "raw_metrics_perturbed/cosine_sim_overall_mean": np.mean(cosine_sim_perturbed_raw_list),
                            "raw_metrics_perturbed/cosine_sim_overall_std": np.std(cosine_sim_perturbed_raw_list),
                            "raw_metrics_perturbed/angle_diff_overall_mean": np.mean(angle_diff_perturbed_raw_list),
                            "raw_metrics_perturbed/angle_diff_overall_std": np.std(angle_diff_perturbed_raw_list),
                            "raw_metrics_perturbed/angle_from_mean_overall_mean": np.mean(angle_from_mean_perturbed_raw_list),
                            "raw_metrics_perturbed/angle_from_mean_overall_std": np.std(angle_from_mean_perturbed_raw_list),
                        })
                
                # Update previous diff for next iteration
                prev_diff = current_diff.clone()
                prev_diff_perturbed = current_diff_perturbed.clone()

            # Continue with existing evaluation code:
            anomaly_scores = self.predict(x_test, y_test)
            metrics = evaluate_anomaly_detection(anomaly_scores, y_test)
            wandb.log({
                "epoch" : epoch+1,
                "evaluation/pr-auc" : metrics['PR-AUC'],
                "evaluation/roc-auc" : metrics['ROC-AUC'],
                "sigma" : self.scheduler.get_sigma(current_t),
                "Train_loss" : loss,
                "Val_loss" :loss,
            })        
    # Predict anomaly scores for the input data
    def predict(self, x_test, y_test=None):
        """
        Predict anomaly scores for the input data using the trained denoiser.
        Args:
            x_test (torch.Tensor): Test data tensor of shape (num_samples, input_dim).
            y_test (torch.Tensor, optional): Labels for test data (not used in unsupervised setting).

        Returns:
            torch.Tensor: Anomaly scores for the input data.
            
        """
        
        
        if self.time_emb_dim > 0:
            self.denoiser.eval()
            batch_size = 8192 # 8192 is a good batch size for most GPUs
            num_samples = x_test.size(0)
            anomaly_scores = torch.zeros(num_samples)

            with torch.no_grad():
                for t in range(1, self.T):
                    for i in range(0, num_samples, batch_size):
                        x_batch = x_test[i:i + batch_size].to(self.device)
                        t_tensor = torch.tensor(t, dtype=torch.int64).repeat(x_batch.size(0)).to(self.device)
                        # alpha_bar_t = self.scheduler.alpha_bar[t]
                        # x_t = torch.sqrt(alpha_bar_t) * x_batch + torch.sqrt(1 - alpha_bar_t) * torch.randn_like(x_batch)
                        x_t, _ = self.scheduler.q_sample(x_batch, t_tensor)
                        x_0_hat = self.denoiser(x_t, t_tensor)
                        scores = torch.mean((x_batch - x_0_hat) ** 2, dim=1).cpu().numpy()
                        anomaly_scores[i:i + batch_size] += scores
            return anomaly_scores
        else:
            self.denoiser.eval()
            batch_size = 8192 # 8192 is a good batch size for most GPUs
            num_samples = x_test.size(0)
            anomaly_scores = torch.zeros(num_samples)

            with torch.no_grad():
                for i in range(0, num_samples, batch_size):
                    x_batch = x_test[i:i + batch_size].to(self.device)
                    t_tensor = torch.tensor(int(self.T / 2), dtype=torch.int64).repeat(x_batch.size(0)).to(self.device)
                    x_0_hat = self.denoiser(x_batch, t_tensor)
                    scores = torch.mean((x_batch - x_0_hat) ** 2, dim=1).cpu().numpy()
                    anomaly_scores[i:i + batch_size] += scores
            return anomaly_scores
            
