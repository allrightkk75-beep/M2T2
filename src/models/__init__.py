from .TransE import TransE
from .BIGRU import BIGRU
from .VAE import VAE


model_dict = {
    'TransE': TransE,
    'BIGRU': BIGRU,
    'VAE': VAE
}
