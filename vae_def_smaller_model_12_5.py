import torch
import torch.nn as nn

class BoneVAE(nn.Module):
    def __init__(self, latent_dim=20):
        super(BoneVAE, self).__init__()
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Flatten()
        )
        # self.encoder = nn.Sequential(
        #     nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),
        #     nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
        #     nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
        #     nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(),
        #     nn.Flatten()
        # )
        
        self.fc_mu = nn.Linear(128*4*4, latent_dim)
        self.fc_logvar = nn.Linear(128*4*4, latent_dim)
        # self.fc_mu = nn.Linear(256*4*4, latent_dim)
        # self.fc_logvar = nn.Linear(256*4*4, latent_dim)

        self.decoder_input = nn.Linear(latent_dim, 128*4*4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1), nn.Sigmoid()
        )
        # self.decoder_input = nn.Linear(latent_dim, 256*4*4)
        # self.decoder = nn.Sequential(
        #     nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
        #     nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
        #     nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
        #     nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid()
        # )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        x_enc = self.encoder(x)
        mu = self.fc_mu(x_enc)
        logvar = self.fc_logvar(x_enc)
        z = self.reparameterize(mu, logvar)
        
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar

    def decode(self, z):
        """
        Decodes a latent vector z into an image.
        This handles the linear projection AND the reshape logic,
        which is tedious to do manually in Julia.
        """
        x_dec = self.decoder_input(z)
        x_dec = x_dec.view(-1, 128, 4, 4) 
        # x_dec = x_dec.view(-1, 256, 4, 4) ### THIS CHANGES BASED ON MODEL CHANNEL SIZE
        reconstruction = self.decoder(x_dec)
        return reconstruction