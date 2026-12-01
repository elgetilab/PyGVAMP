import torch
import torch.nn as nn
import random
import numpy as np
from typing import Union, Tuple
from pygv.classifier.SoftmaxMLP import SoftmaxMLP
from torch_geometric.nn.models import MLP
import os
import datetime
from pygv.utils.plotting import plot_vamp_scores
from pygv.utils.nn_utils import monitor_gradients
from tqdm import tqdm
from pygv.vampnet.nan_guard import (NaNBatchGuard, NonFiniteTrainingError,
                                    DEFAULT_MAX_CONSECUTIVE_NAN_BATCHES)


class VAMPNet(nn.Module):
    def __init__(self,
                 encoder,
                 vamp_score,
                 # Embedding options
                 embedding_module=None,
                 embedding_in_dim=None,
                 embedding_out_dim=None,
                 embedding_hidden_dim=64,
                 embedding_num_layers=2,
                 embedding_dropout=0.0,
                 embedding_act='elu',
                 embedding_norm=None,
                 # Classifier options
                 classifier_module=None,
                 n_classes=None,
                 classifier_hidden_dim=64,
                 classifier_num_layers=2,
                 classifier_dropout=0.0,
                 classifier_act='elu',
                 classifier_norm=None,
                 # Other parameters
                 lag_time=1,
                 training_jitter=1e-6):
        """
        Initialize the VAMPNet with encoder, classifier, and VAMP score.

        Parameters
        ----------
        encoder : nn.Module
            The encoder network for dimensionality reduction
        vamp_score : nn.Module
            Module for calculating VAMP scores

        embedding_module : nn.Module, optional
            Custom embedding module (takes precedence if provided)
        embedding_in_dim : int, optional
            Input dimension for built-in embedding MLP
        embedding_out_dim : int, optional
            Output dimension for built-in embedding MLP
        embedding_hidden_dim : int, default=64
            Hidden dimension for built-in embedding MLP
        embedding_num_layers : int, default=2
            Number of layers for built-in embedding MLP
        embedding_dropout : float, default=0.0
            Dropout rate for built-in embedding MLP
        embedding_act : str or callable, default='relu'
            Activation function for built-in embedding MLP
        embedding_norm : str or callable, default=None
            Normalization for built-in embedding MLP

        classifier_module : nn.Module, optional
            Custom classifier module (takes precedence if provided)
        n_classes : int, optional
            Number of output classes for built-in classifier
        classifier_hidden_dim : int, default=64
            Hidden dimension for built-in classifier
        classifier_num_layers : int, default=2
            Number of layers for built-in classifier
        classifier_dropout : float, default=0.0
            Dropout rate for built-in classifier
        classifier_act : str or callable, default='relu'
            Activation function for built-in classifier
        classifier_norm : str or callable, default=None
            Normalization for built-in classifier

        lag_time : float, default=1
            Lag time in ns, only a logging parameter
        """
        super(VAMPNet, self).__init__()

        self.encoder = encoder
        self.vamp_score = vamp_score
        self.lag_time = lag_time
        self.training_jitter = training_jitter
        self.optimizer = None

        # Set up embedding module if needed
        if embedding_module is not None:
            # Use custom embedding module
            self.embedding_module = embedding_module
        elif embedding_in_dim is not None and embedding_out_dim is not None:
            # Create built-in MLP embedding
            self.embedding_module = MLP(
                in_channels=embedding_in_dim,
                hidden_channels=embedding_hidden_dim,
                out_channels=embedding_out_dim,
                num_layers=embedding_num_layers,
                dropout=embedding_dropout,
                act=embedding_act,
                norm=embedding_norm
            )
        else:
            # No embedding needed
            self.embedding_module = None

        # Handle classifier setup
        if classifier_module is not None:
            # User provided a custom classifier module
            self.classifier_module = classifier_module
        elif n_classes is not None:
            # Create built-in SoftmaxMLP classifier
            encoder_output_dim = getattr(encoder, 'output_dim', None)
            if encoder_output_dim is None:
                # Try to infer from hidden_dim if output_dim not found
                encoder_output_dim = getattr(encoder, 'hidden_dim', 64)

            # Create SoftmaxMLP classifier
            self.classifier_module = SoftmaxMLP(
                in_channels=encoder_output_dim,
                hidden_channels=classifier_hidden_dim,
                out_channels=n_classes,
                num_layers=classifier_num_layers,
                dropout=classifier_dropout,
                act=classifier_act,
                norm=classifier_norm
            )
        else:
            # No classifier specified
            self.classifier_module = None

        #self.add_module('embedding_module', embedding_module)
        self.add_module('encoder', encoder)
        self.add_module('classifier_module', classifier_module)

    def _encoder_kwargs(self, data):
        """Extra kwargs for encoders that need more than (x, edge_index, edge_attr).

        Equivariant encoders (PaiNN) declare ``requires_pos`` and receive node
        positions; every other encoder keeps the original signature untouched.
        Failing loudly here beats a silent fallback to a distance-only path, which
        would quietly turn PaiNN into an expensive SchNet.
        """
        if not getattr(self.encoder, 'requires_pos', False):
            return {}
        pos = getattr(data, 'pos', None)
        if pos is None:
            raise ValueError(
                f"{type(self.encoder).__name__} requires node positions, but the "
                "graph has no `pos`. Rebuild the dataset with a version that "
                "attaches positions (pygv/dataset/vampnet_dataset.py)."
            )
        return {'pos': pos}

    def forward(
            self,
            data,
            return_features: bool = False,
            apply_classifier: bool = True
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Transform input data through the model, with improved gradient flow.

        Args:
            data: Input PyG graph data object
            return_features: Whether to return encoder features
            apply_classifier: Whether to apply classifier to get class probabilities

        Returns:
            If apply_classifier is True:
                If return_features is True: (class_probs, features)
                Else: class_probs
            Else:
                features
        """
        # Extract graph components
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr if hasattr(data, 'edge_attr') else None
        batch = data.batch if hasattr(data, 'batch') else None

        # Apply embedding module to node and edge features if provided
        if self.embedding_module is not None:
            # Add a skip connection for better gradient flow
            if hasattr(self.embedding_module, 'node_embedding') and hasattr(self.embedding_module, 'edge_embedding'):
                # Module has separate functions for node and edge embeddings
                embedded_x = self.embedding_module.node_embedding(x)
                x = embedded_x  # Direct assignment with no skip connection for node features

                if edge_attr is not None and self.embedding_module.edge_embedding is not None:
                    # Add skip connection for edge features if dimensions match
                    edge_embedded = self.embedding_module.edge_embedding(edge_attr)
                    if edge_embedded.size(-1) == edge_attr.size(-1):
                        edge_attr = edge_embedded + edge_attr  # Skip connection
                    else:
                        edge_attr = edge_embedded  # Direct assignment if dimensions don't match
            else:
                # Assume single embedding function for nodes
                x = self.embedding_module(x)

        # Track if we have a batch dimension
        has_batch = batch is not None

        # Ensure proper batch dimension if missing
        if not has_batch and len(x) > 1:
            # Create a batch vector with all zeros (single graph)
            batch = torch.zeros(x.size(0), device=x.device, dtype=torch.long)

        # Add a small jitter to prevent identical representations (helps with gradient flow)
        if self.training and x.requires_grad:
            x = x + torch.randn_like(x) * self.training_jitter

        try:
            # Pass through encoder
            features = self.encoder(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                batch=batch,
                **self._encoder_kwargs(data)
            )

            # Handle case where encoder returns a tuple
            if isinstance(features, tuple):
                features = features[0]

        except RuntimeError as e:
            # Provide helpful error messages for common issues
            if "Expected tensor for argument" in str(e):
                raise RuntimeError(f"Encoder error - check input dimensions: {str(e)}\n"
                                   f"x shape: {x.shape}, edge_index shape: {edge_index.shape}, "
                                   f"batch: {'is None' if batch is None else batch.shape}")
            elif "CUDA out of memory" in str(e):
                raise RuntimeError(f"CUDA out of memory in encoder. Try reducing batch size.")
            else:
                # Re-raise the original error
                raise

        # Apply classifier if requested
        if apply_classifier and self.classifier_module is not None:
            # Use try-except for better error messages
            try:
                probs = self.classifier_module(features)

                # NaN outputs are returned as-is.  They used to be rewritten to
                # 1e-6 here, which turned a diverged model into constant outputs
                # and a silent VAMP-2 = 1.0.  fit() counts non-finite batches and
                # aborts (pygv/vampnet/nan_guard.py); analysis refuses NaN probs.

                if return_features:
                    return probs, features
                else:
                    return probs, torch.empty(1)
            except RuntimeError as e:
                if "size mismatch" in str(e):
                    raise RuntimeError(f"Size mismatch in classifier: expected input of shape "
                                       f"{getattr(self.classifier_module, 'in_channels', 'unknown')}, "
                                       f"but got {features.shape}")
                else:
                    raise
        else:
            return torch.empty(1), features

    def get_attention(self, data, device=None):
        """
        Extract attention maps from the encoder for the given data.

        This function runs the forward pass up to the encoder step and returns
        the attention matrices if available.

        Parameters
        ----------
        data : torch_geometric.data.Data or Batch
            PyTorch Geometric data object containing graph information
        device : str or torch.device, optional
            Device to run computation on. If None, uses the model's current device

        Returns
        -------
        tuple
            (features, attentions) where:
            - features: The encoded features/embedding
            - attentions: List of attention matrices or None if attention isn't used
        """
        # Set device
        if device is None:
            device = next(self.parameters()).device

        # Move data to device if needed
        if data.x.device != device:
            data = data.to(device)

        # Set model to eval mode for attention extraction
        was_training = self.training
        self.eval()

        with torch.no_grad():
            # Extract graph components
            x = data.x
            edge_index = data.edge_index
            edge_attr = data.edge_attr if hasattr(data, 'edge_attr') else None
            batch = data.batch if hasattr(data, 'batch') else None

            # Apply embedding module if available
            if self.embedding_module is not None:
                if hasattr(self.embedding_module, 'node_embedding') and hasattr(self.embedding_module,
                                                                                'edge_embedding'):
                    # Module has separate functions for node and edge embeddings
                    x = self.embedding_module.node_embedding(x)
                    if edge_attr is not None and self.embedding_module.edge_embedding is not None:
                        edge_attr = self.embedding_module.edge_embedding(edge_attr)
                else:
                    # Assume single embedding function for nodes
                    x = self.embedding_module(x)

            # Pass through encoder to get features and attention
            encoder_output = self.encoder(x, edge_index, edge_attr, batch,
                                          **self._encoder_kwargs(data))

            # Handle different return types from the encoder
            if isinstance(encoder_output, tuple) and len(encoder_output) > 1:
                features, attention_info = encoder_output

                # Check if attention_info is a tuple containing attention
                if isinstance(attention_info, tuple) and len(attention_info) > 1:
                    _, attention_maps = attention_info
                    attentions = attention_maps
                else:
                    attentions = attention_info
            else:
                features = encoder_output
                attentions = None

        # Restore training mode
        if was_training:
            self.train()

        return features, attentions

    def transform(self, data, return_features=False):
        """
        Transform data into state probabilities.

        Parameters
        ----------
        data : torch.Tensor or torch_geometric.data.Data
            Input data
        return_features : bool, default=False
            Whether to also return encoder features

        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            If return_features is True: (probs, features)
            Else: probs
        """
        if self.classifier_module is None:
            raise ValueError("Classifier module is not defined. Cannot transform data.")

        return self.forward(data, return_features=return_features, apply_classifier=True)

    def get_embeddings(self, data):
        """
        Get just the embeddings without passing through the encoder.

        Args:
            data: Input data

        Returns:
            Embedded features
        """
        if self.embedding_module is None:
            return data

        if hasattr(data, 'x') and hasattr(data, 'edge_index'):
            # Graph data
            x = data.x
            edge_attr = data.edge_attr if hasattr(data, 'edge_attr') else None

            if hasattr(self.embedding_module, 'node_embedding') and hasattr(self.embedding_module, 'edge_embedding'):
                node_emb = self.embedding_module.node_embedding(x)
                edge_emb = None
                if edge_attr is not None and self.embedding_module.edge_embedding is not None:
                    edge_emb = self.embedding_module.edge_embedding(edge_attr)
                return node_emb, edge_emb
            else:
                return self.embedding_module(x)
        else:
            # Regular tensor data
            return self.embedding_module(data)

    def warm_restart_with_new_k(self, new_k: int) -> None:
        """
        Replace the classifier head with one sized for ``new_k`` output states.

        Preserves the encoder, the embedding module, and the BatchNorm running
        statistics inside them (their ``nn.Module`` objects are untouched).
        Only the classifier is rebuilt — so any BN *inside* the classifier
        gets fresh running stats, because its dimensions change with ``new_k``.

        Note: the optimizer must be recreated by the caller after this method
        returns, because ``self.classifier_module``'s parameter references are
        new (and the old Adam/AdamW moments are meaningless for them).

        Parameters
        ----------
        new_k : int
            New classifier output dimension (number of states).

        Raises
        ------
        ValueError
            If ``new_k < 2`` or if the existing classifier does not expose
            its construction hyperparameters (i.e. is not a ``SoftmaxMLP``).
        """
        if new_k < 2:
            raise ValueError(f"new_k must be >= 2, got {new_k}")
        old = self.classifier_module
        if old is None:
            raise ValueError("warm_restart_with_new_k requires an existing classifier_module")
        required = ("in_channels", "hidden_channels", "num_layers",
                    "dropout", "act", "norm")
        missing = [a for a in required if not hasattr(old, a)]
        if missing:
            raise ValueError(
                f"Existing classifier is missing hyperparameter attributes "
                f"{missing}; cannot warm-restart.  Rebuild with --warm_start_retrains "
                f"disabled, or upgrade the classifier to expose these fields."
            )
        new_classifier = SoftmaxMLP(
            in_channels=old.in_channels,
            hidden_channels=old.hidden_channels,
            out_channels=new_k,
            num_layers=old.num_layers,
            dropout=old.dropout,
            act=old.act,
            norm=old.norm,
        )
        # Move the fresh classifier to the same device as the existing one.
        try:
            existing_device = next(old.parameters()).device
            new_classifier = new_classifier.to(existing_device)
        except StopIteration:
            pass
        self.classifier_module = new_classifier

    def save(self, filepath, save_optimizer=False, optimizer=None, metadata=None):
        """
        Save the VAMPNet model to disk, including all components and optional metadata.

        Parameters
        ----------
        filepath : str
            Path to save the model
        save_optimizer : bool, default=False
            Whether to save optimizer state
        optimizer : torch.optim.Optimizer, optional
            Optimizer to save if save_optimizer is True
        metadata : dict, optional
            Additional metadata to save with the model (e.g., training parameters, dataset info)
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Prepare components to save
        save_dict = {
            'model_state_dict': self.state_dict(),
            'encoder_type': type(self.encoder).__name__,
            'encoder_params': getattr(self.encoder, 'params', {}),
            'vamp_score_config': {
                'epsilon': getattr(self.vamp_score, 'epsilon', 1e-6),
                'mode': getattr(self.vamp_score, 'mode', 'regularize')
            },
            'has_embedding': self.embedding_module is not None,
            'has_classifier': self.classifier_module is not None,
            'lag_time': self.lag_time,
            'timestamp': datetime.datetime.now().isoformat()
        }

        # Add optimizer state if requested
        if save_optimizer and optimizer is not None:
            save_dict['optimizer_state_dict'] = optimizer.state_dict()
            save_dict['optimizer_type'] = type(optimizer).__name__

        # Add metadata
        if metadata is not None:
            save_dict['metadata'] = metadata

        # Save architecture-specific details
        if self.embedding_module is not None:
            save_dict['embedding_type'] = type(self.embedding_module).__name__

            # Save MLP configuration if using standard MLP
            if isinstance(self.embedding_module, MLP):
                save_dict['embedding_config'] = {
                    'in_channels': self.embedding_module.in_channels,
                    'hidden_channels': self.embedding_module.hidden_channels,
                    'out_channels': self.embedding_module.out_channels,
                    'num_layers': self.embedding_module.num_layers,
                }

        if isinstance(self.classifier_module, SoftmaxMLP):
            # For SoftmaxMLP
            # Check if mlp exists and get hidden_channels if it does
            mlp_hidden_channels = None
            if hasattr(self.classifier_module, 'mlp') and self.classifier_module.mlp is not None:
                mlp_hidden_channels = getattr(self.classifier_module.mlp, 'hidden_channels', None)

            # Get output dimension from final layer
            # The Sequential contains Linear + Softmax, so we need to access the Linear part
            if isinstance(self.classifier_module.final_layer, nn.Sequential):
                # Find the Linear layer in the Sequential
                for module in self.classifier_module.final_layer:
                    if isinstance(module, nn.Linear):
                        out_channels = module.out_features
                        break
                else:
                    # Fallback if no Linear layer found
                    out_channels = None
            elif isinstance(self.classifier_module.final_layer, nn.Linear):
                # Direct Linear layer
                out_channels = self.classifier_module.final_layer.out_features
            else:
                out_channels = None

            # Create config dictionary
            save_dict['classifier_config'] = {
                'in_channels': getattr(self.classifier_module, 'in_channels', None),
                'hidden_channels': mlp_hidden_channels,
                'out_channels': out_channels,
                'num_layers': getattr(self.classifier_module, 'num_layers', None),
            }

        # Save to file
        torch.save(save_dict, filepath)
        print(f"Model saved to {filepath}")

    @classmethod
    def load(cls, filepath, encoder_class, vamp_score_class,
             embedding_class=None, classifier_class=None, map_location=None):
        """
        Load a VAMPNet model from disk.

        Parameters
        ----------
        filepath : str
            Path to the saved model
        encoder_class : class
            Class of the encoder network
        vamp_score_class : class
            Class of the VAMP score module
        embedding_class : class, optional
            Class of the embedding module if used
        classifier_class : class, optional
            Class of the classifier module if used
        map_location : str or torch.device, optional
            Device to load the model to

        Returns
        -------
        tuple
            (loaded_model, metadata)
        """
        # Load saved dictionary
        try:
            checkpoint = torch.load(filepath, map_location=map_location, weights_only=False)
        except Exception as e:
            raise IOError(f"Error loading model from {filepath}: {str(e)}")

        # Extract metadata
        metadata = checkpoint.get('metadata', {})

        try:
            # Create VAMP score module
            vamp_score_config = checkpoint.get('vamp_score_config', {})
            vamp_score = vamp_score_class(
                epsilon=vamp_score_config.get('epsilon', 1e-6),
                mode=vamp_score_config.get('mode', 'regularize')
            )

            # Create encoder
            encoder_params = checkpoint.get('encoder_params', {})
            encoder = encoder_class(**encoder_params)

            # Create embedding module if needed
            embedding_module = None
            if checkpoint.get('has_embedding', False):
                if embedding_class is None:
                    print("Warning: Model was saved with an embedding module, but no embedding_class provided.")
                else:
                    if 'embedding_config' in checkpoint and (embedding_class == MLP or
                                                             hasattr(embedding_class, 'in_channels')):
                        # Create embedding with saved config
                        config = checkpoint['embedding_config']
                        try:
                            embedding_module = embedding_class(
                                in_channels=config.get('in_channels'),
                                hidden_channels=config.get('hidden_channels'),
                                out_channels=config.get('out_channels'),
                                num_layers=config.get('num_layers', 2)
                            )
                        except TypeError as e:
                            print(f"Warning: Could not create embedding with saved config: {str(e)}")
                            print("Creating with default parameters instead.")
                            embedding_module = embedding_class()
                    else:
                        # Create custom embedding with default params
                        embedding_module = embedding_class()

            # Create classifier module if needed
            classifier_module = None
            if checkpoint.get('has_classifier', False):
                if classifier_class is None:
                    print("Warning: Model was saved with a classifier module, but no classifier_class provided.")
                else:
                    if 'classifier_config' in checkpoint and classifier_class == SoftmaxMLP:
                        # Create SoftmaxMLP classifier with saved config
                        config = checkpoint['classifier_config']
                        try:
                            classifier_module = classifier_class(
                                in_channels=config.get('in_channels'),
                                hidden_channels=config.get('hidden_channels'),
                                out_channels=config.get('out_channels'),
                                num_layers=config.get('num_layers', 2)
                            )
                        except TypeError as e:
                            print(f"Warning: Could not create classifier with saved config: {str(e)}")
                            print("Creating with default parameters instead.")
                            classifier_module = classifier_class()
                    else:
                        # Create custom classifier with default params
                        classifier_module = classifier_class()

            # Get lag time with fallback
            lag_time = checkpoint.get('lag_time', 1)

            # Create VAMPNet model
            model = cls(
                encoder=encoder,
                vamp_score=vamp_score,
                embedding_module=embedding_module,
                classifier_module=classifier_module,
                lag_time=lag_time
            )

            # Load state dict
            model.load_state_dict(checkpoint['model_state_dict'])

            print(f"Model successfully loaded from {filepath}")
            return model, metadata

        except KeyError as e:
            raise KeyError(f"Missing key in checkpoint file: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"Error reconstructing model: {str(e)}")

    def _save_resume_state(self, filepath, *, epoch, optimizer, scheduler, best_score,
                           plateau_ref, no_improvement_count, global_batch, history,
                           best_model_state=None):
        """Write a resumable training state.

        Distinct from ``save_complete_model``, which pickles the model object only.
        Resuming needs the optimizer moments, the scheduler position, the
        early-stopping bookkeeping and the RNG state as well — otherwise a resumed
        run restarts Adam and the data order, which is a different trajectory.

        Written atomically (tmp + replace) because the thing we are defending
        against is the process dying at an arbitrary instant.
        """
        state = {
            'epoch': epoch,  # last COMPLETED epoch, 0-based
            'model_state': self.state_dict(),
            # The best weights are NOT the same as the current weights: the best may
            # be several epochs back. Carrying them explicitly keeps best_score and
            # the weights it refers to consistent across a resume.
            'best_model_state': best_model_state,
            'optimizer_state': optimizer.state_dict() if optimizer is not None else None,
            'scheduler_state': scheduler.state_dict() if scheduler is not None else None,
            'best_score': best_score,
            'plateau_ref': plateau_ref,
            'no_improvement_count': no_improvement_count,
            'global_batch': global_batch,
            'history': history,
            'rng': {
                'python': random.getstate(),
                'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        tmp = filepath + '.tmp'
        torch.save(state, tmp)
        os.replace(tmp, filepath)

    def _load_resume_state(self, filepath, optimizer, scheduler, history, device, verbose=True):
        """Restore state written by :meth:`_save_resume_state`.

        Returns
        -------
        tuple
            (start_epoch, best_score, plateau_ref, no_improvement_count,
             global_batch, history)
        """
        state = torch.load(filepath, map_location=device, weights_only=False)

        self.load_state_dict(state['model_state'])
        if optimizer is not None and state.get('optimizer_state') is not None:
            optimizer.load_state_dict(state['optimizer_state'])
        if scheduler is not None and state.get('scheduler_state') is not None:
            scheduler.load_state_dict(state['scheduler_state'])

        rng = state.get('rng') or {}
        try:
            if rng.get('python') is not None:
                random.setstate(rng['python'])
            if rng.get('numpy') is not None:
                np.random.set_state(rng['numpy'])
            if rng.get('torch') is not None:
                torch.set_rng_state(rng['torch'].cpu() if hasattr(rng['torch'], 'cpu') else rng['torch'])
            if rng.get('cuda') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng['cuda'])
        except Exception as e:
            # A restored-but-imperfect RNG is far better than refusing to resume.
            print(f"Warning: could not fully restore RNG state ({e}); continuing.")

        start_epoch = int(state['epoch']) + 1
        if verbose:
            print(f"Loaded resume state from {filepath} (completed {start_epoch} epochs, "
                  f"best score {state['best_score']:.4f})")

        return (
            start_epoch,
            state['best_score'],
            state.get('plateau_ref', float('-inf')),
            int(state.get('no_improvement_count', 0)),
            int(state.get('global_batch', 1)),
            state.get('history', history),
            state.get('best_model_state'),
        )

    def save_complete_model(self, filepath):
        """
        Save the complete VAMPNet model to disk.

        This method saves the entire model structure (including all components)
        without requiring component classes during loading.

        Parameters
        ----------
        filepath : str
            Path to save the complete model
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Save the complete model with torch.save
        torch.save(self, filepath)
        print(f"Complete model saved to {filepath}")

    @staticmethod
    def load_complete_model(filepath, map_location=None):
        """
        Load a complete VAMPNet model from disk.

        This method loads the entire model structure as it was saved,
        without requiring component classes to be specified.

        Parameters
        ----------
        filepath : str
            Path to the saved complete model
        map_location : str or torch.device, optional
            Device to load the model to

        Returns
        -------
        VAMPNet
            Loaded model
        """
        try:
            # Load the complete model
            model = torch.load(filepath, map_location=map_location, weights_only=False)
            print(f"Complete model loaded from {filepath}")
            return model
        except Exception as e:
            raise RuntimeError(f"Error loading model from {filepath}: {str(e)}")

    def get_config(self):
        """
        Get the configuration of the VAMPNet model for reproducibility.

        Returns
        -------
        dict
            Configuration dictionary
        """
        config = {
            'encoder_type': type(self.encoder).__name__,
            'vamp_score_type': type(self.vamp_score).__name__,
            'embedding_type': type(self.embedding_module).__name__ if self.embedding_module else None,
            'classifier_type': type(self.classifier_module).__name__ if self.classifier_module else None,
            'lag_time': self.lag_time
        }

        # Add encoder details
        if hasattr(self.encoder, 'get_config'):
            config['encoder_config'] = self.encoder.get_config()
        elif hasattr(self.encoder, 'params'):
            config['encoder_config'] = self.encoder.params

        # Add embedding details
        if isinstance(self.embedding_module, MLP):
            config['embedding_config'] = {
                'in_channels': self.embedding_module.in_channels,
                'hidden_channels': self.embedding_module.hidden_channels,
                'out_channels': self.embedding_module.out_channels,
                'num_layers': self.embedding_module.num_layers,
            }

        # Add classifier details
        if isinstance(self.classifier_module, SoftmaxMLP):
            config['classifier_config'] = {
                'in_channels': getattr(self.classifier_module, 'in_channels', None),
                'hidden_channels': getattr(self.classifier_module.mlp, 'hidden_channels', None)
                if getattr(self.classifier_module, 'mlp', None) else None,
                'out_channels': self.classifier_module.final_layer.out_features,
                'num_layers': getattr(self.classifier_module, 'num_layers', None),
            }

        return config

    def fit(
            self,
            train_loader,
            test_loader=None,
            optimizer=None,
            scheduler=None,
            n_epochs=100,
            device=None,
            learning_rate=0.001,
            weight_decay=1e-5,
            save_dir="models",
            save_every=None,
            clip_grad_norm=None,
            verbose=True,
            show_batch_vamp=False,
            check_grad_stats=False,
            plot_scores=True,
            plot_path=None,
            smoothing=5,
            sample_validate_every=100,  # Validate on a sample batch every N batches
            early_stopping=None,  # Number of epochs with no improvement to trigger early stopping
            early_stopping_tol=0.0,       # Relative improvement threshold for "no improvement"
            early_stopping_min_epochs=0,  # Warmup: don't trigger early stopping before this epoch
            resume_state_path=None,  # Path to a resume_state.pt written by a previous, interrupted run
            callbacks=None,
            max_consecutive_nan_batches=DEFAULT_MAX_CONSECUTIVE_NAN_BATCHES,
    ):
        """
        Train the VAMPNet model using the provided data loader.

        Parameters
        ----------
        train_loader : DataLoader
            DataLoader providing batches of (x_t0, x_t1) time-lagged pairs for training
        test_loader : DataLoader, optional
            DataLoader providing batches of (x_t0, x_t1) time-lagged pairs for validation
        optimizer : torch.optim.Optimizer, optional
            PyTorch optimizer. If None, Adam optimizer will be created
        n_epochs : int, default=100
            Number of training epochs
        device : str or torch.device, optional
            Device to train on. If None, will use CUDA if available, else CPU
        learning_rate : float, default=0.001
            Learning rate for optimizer (if optimizer is None)
        weight_decay : float, default=1e-5
            Weight decay for optimizer (if optimizer is None)
        save_dir : str, default="models"
            Directory to save model checkpoints
        save_every : int, optional
            Save model every N epochs. If None, only saves final model
        clip_grad_norm : float, optional
            Maximum norm for gradient clipping. If None, no clipping is performed
        verbose : bool, default=True
            Whether to print training progress
        show_batch_vamp : bool, default=False
            Print VAMP score during each batch iteration
        check_grad_stats : bool, default=False
            Print gradient information
        plot_scores : bool, default=True
            Whether to plot training and validation scores after training
        plot_path : str, optional
            Path to save the score plots. If None, uses save_dir/vampnet_training_scores.png
        smoothing : int, default=5
            Window size for smoothing the score plots
        sample_validate_every : int, default=100
            Check validation performance on a single batch every N training batches
        early_stopping : int, optional
            Patience — stop after this many consecutive epochs without a
            meaningful Val VAMP improvement.  None (default) disables early
            stopping.  See ``early_stopping_tol`` for what "meaningful" means.
        early_stopping_tol : float, default=0.0
            Relative improvement threshold for the plateau counter.  An epoch
            counts as an "improvement" only when ``val > plateau_ref * (1 + tol)``
            (or ``val > plateau_ref + tol`` if ``plateau_ref <= 0``).  At 0.0
            (default) any strict improvement resets the counter — matches the
            historical behaviour.  Typical non-zero value: ``5e-4`` (0.05%
            relative per-epoch gain required; sits above Val-VAMP plateau
            noise floor).
        early_stopping_min_epochs : int, default=0
            Warmup — no early-stopping trigger before this epoch.  Protects
            against stopping during the initial noisy climb.  Typical value
            for warm-started retrains on 50-epoch budgets: 10.
        callbacks : list, optional
            List of callback functions to call after each epoch
        max_consecutive_nan_batches : int, default=3
            Abort with :class:`NonFiniteTrainingError` once this many training
            batches in a row have non-finite outputs or loss.  Such batches are
            skipped (no optimizer step) and counted in ``history['nan_batches']``.
            A non-finite epoch validation score aborts immediately.

        Returns
        -------
        dict
            Dictionary containing training history
        """
        # Set device
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            device = torch.device(device)

        # Move model to device
        self.to(device)

        # Create optimizer if not provided
        if optimizer is None:
            optimizer = torch.optim.Adam(
                self.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        self.optimizer = optimizer

        # Create save directory if it doesn't exist
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        # Helper function to move batch to device
        def to_device(batch, device_):
            x_t0, x_t1 = batch
            return (x_t0.to(device_, non_blocking=True),
                    x_t1.to(device_, non_blocking=True))

        # Training history
        history = {
            'train_scores': [],  # Training scores for each epoch
            'batch_train_scores': [],  # Training scores for selected batches
            'batch_val_scores': [],  # Validation scores on samples
            'batch_indices': [],  # Corresponding batch indices
            'epoch_val_scores': [],  # Full validation scores per epoch (concat — model-selection metric)
            'epoch_val_perbatch_mean': [],  # Per-batch averaged val VAMP (paper-comparable)
            'epoch_val_perbatch_std': [],   # Std across val batches
            'epochs': []  # Epoch numbers
        }

        # Initialize variables
        best_score = float('-inf')     # strict best — drives model selection
        plateau_ref = float('-inf')    # tolerance-aware ratchet — drives patience counter
        best_model_state = None
        no_improvement_count = 0
        global_batch = 1
        start_epoch = 0
        epochs_run = 0

        # Resume from an interrupted run.  Restores optimizer/scheduler moments and
        # RNG state as well as weights, so a resumed run continues the same
        # trajectory rather than restarting Adam and the data order.
        if resume_state_path is not None and os.path.isfile(resume_state_path):
            (start_epoch, best_score, plateau_ref, no_improvement_count, global_batch,
             history, best_model_state) = self._load_resume_state(
                resume_state_path, optimizer, scheduler, history, device, verbose=verbose
            )
            if start_epoch >= n_epochs:
                print(f"Resume state is already at epoch {start_epoch}/{n_epochs}; nothing left to train.")

        if verbose:
            print(f"Starting training for {n_epochs} epochs on {device}")
            if start_epoch:
                print(f"Resuming at epoch {start_epoch + 1}/{n_epochs}")
            if test_loader is not None:
                print(f"Using quick validation every {sample_validate_every} batches")
                print(f"Performing full validation after each epoch")
            if early_stopping:
                print(
                    f"Early stopping: patience={early_stopping} "
                    f"(rel tol={early_stopping_tol}, min_epochs={early_stopping_min_epochs})"
                )

        nan_guard = NaNBatchGuard(max_consecutive=max_consecutive_nan_batches,
                                  verbose=True)

        # Training loop over epochs
        for epoch in range(start_epoch, n_epochs):
            # Set model to train mode
            self.train()

            epoch_score_sum = 0.0
            n_batches = 0

            # Use tqdm for progress bar if verbose
            iterator = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{n_epochs}", leave=True) if verbose else train_loader

            # Process batches
            for batch_idx, batch in enumerate(iterator):
                # Move batch to device
                data_t0, data_t1 = to_device(batch, device)

                # Zero gradients
                optimizer.zero_grad()

                # Forward pass
                chi_t0, _ = self.forward(data_t0, apply_classifier=True)
                chi_t1, _ = self.forward(data_t1, apply_classifier=True)

                # Non-finite outputs: skip the batch before the loss (an SVD of
                # NaN covariances may itself raise), count it, abort past the
                # threshold.  A no-op on finite batches.
                where = f"in epoch {epoch + 1}, batch {batch_idx}"
                if not nan_guard.batch_is_finite(chi_t0, chi_t1, where=where):
                    continue

                # Calculate VAMP loss (negative VAMP score)
                loss = self.vamp_score.loss(chi_t0, chi_t1)

                # Get positive VAMP score for logging
                vamp_score_val = -loss.item()

                # Non-finite loss: same treatment (was: print and skip, uncounted)
                if not nan_guard.batch_is_finite(loss, where=where):
                    continue

                # Backward pass
                loss.backward()

                if check_grad_stats and batch_idx % 500 == 0:
                    from pygv.utils.analysis import monitor_gradients
                    grad_stats = monitor_gradients(self, epoch, batch_idx=batch_idx)
                    if grad_stats:
                        if grad_stats['max'] > 10.0:
                            print("⚠️ WARNING: Potential exploding gradients detected!")
                        if grad_stats['small_percent'] > 50.0:
                            print("⚠️ WARNING: Potential vanishing gradients detected!")

                # Gradient clipping if requested
                if clip_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=clip_grad_norm)

                # Optimizer step
                optimizer.step()

                # Update metrics
                epoch_score_sum += vamp_score_val
                n_batches += 1

                # Show batch VAMP score if requested
                if show_batch_vamp and batch_idx % 10 == 0:
                    current_avg = epoch_score_sum / n_batches
                    print(f"Batch {batch_idx}/{len(train_loader)}, VAMP: {vamp_score_val:.4f}, Avg: {current_avg:.4f}")

                # Perform quick validation check at regular intervals
                if test_loader is not None and global_batch % sample_validate_every == 0:
                    sample_val_score = self.quick_evaluate(test_loader, device)

                    if sample_val_score is not None:
                        # Store scores for this batch
                        history['batch_train_scores'].append(vamp_score_val)
                        history['batch_val_scores'].append(sample_val_score)
                        history['batch_indices'].append(global_batch)

                        # Update in progress bar
                        if verbose:
                            iterator.set_postfix({
                                'train_vamp': f"{vamp_score_val:.4f}",
                                'sample_val': f"{sample_val_score:.4f}"
                            })

                global_batch += 1

            # End of epoch
            history['nan_batches'] = nan_guard.total
            nan_guard.check_epoch_has_steps(n_batches, where=f"in epoch {epoch + 1}")

            # Calculate average train score for this epoch
            avg_train_score = epoch_score_sum / max(1, n_batches)
            history['train_scores'].append(avg_train_score)
            history['epochs'].append(epoch)

            # Perform full validation after each epoch if test loader exists.
            # evaluate() returns BOTH scoring methodologies side-by-side:
            #   concat       — our default, unbiased; drives model selection
            #   perbatch_mean — paper's methodology (Ghorbani 2022 / deeptime),
            #                   reported additionally for cross-paper comparison
            # See evaluate() docstring and claude/VILLIN_REPRO_V10_LOG.md.
            current_val_score = None
            if test_loader is not None:
                eval_scores = self.evaluate(test_loader, device)
                current_val_score = eval_scores['concat']
                pb_mean = eval_scores['perbatch_mean']
                pb_std = eval_scores['perbatch_std']
                history['epoch_val_scores'].append(current_val_score)
                history['epoch_val_perbatch_mean'].append(pb_mean)
                history['epoch_val_perbatch_std'].append(pb_std)

                if verbose:
                    print(
                        f"Epoch {epoch + 1}/{n_epochs}, Train VAMP: {avg_train_score:.4f}, "
                        f"Val VAMP: concat={current_val_score:.4f}, "
                        f"perbatch={pb_mean:.4f}±{pb_std:.4f}")
            else:
                # Use training score if no validation data
                current_val_score = avg_train_score
                if verbose:
                    print(f"Epoch {epoch + 1}/{n_epochs}, Train VAMP: {avg_train_score:.4f}")
            nan_guard.check_epoch_score(current_val_score, where=f"after epoch {epoch + 1}")

            # This epoch's work is done — count it, so an early-stopped or resumed
            # run reports the true number of epochs behind the saved model.
            epochs_run = epoch + 1

            # Model selection — always saves on strict improvement.
            if current_val_score > best_score:
                best_score = current_val_score
                best_model_state = {k: v.cpu().clone() for k, v in self.state_dict().items()}
                if save_dir:
                    self.save_complete_model(os.path.join(save_dir, "best_model.pt"))
                if verbose:
                    print(f"New best model with score: {best_score:.4f}")

            # Plateau counter — separate ratchet using the tolerance threshold.
            if plateau_ref == float('-inf'):
                threshold = float('-inf')
            elif plateau_ref > 0:
                threshold = plateau_ref * (1.0 + early_stopping_tol)
            else:
                threshold = plateau_ref + early_stopping_tol

            if current_val_score > threshold:
                plateau_ref = current_val_score
                no_improvement_count = 0
            else:
                no_improvement_count += 1
                if verbose:
                    print(f"No improvement for {no_improvement_count} epochs. "
                          f"Best score: {best_score:.4f}")

            # Early stopping — respects min_epochs warmup.
            if (early_stopping
                    and (epoch + 1) >= early_stopping_min_epochs
                    and no_improvement_count >= early_stopping):
                print(f"Early stopping triggered after {no_improvement_count} epochs "
                      f"below plateau threshold (rel tol={early_stopping_tol}).")
                break

            # Save checkpoint if requested
            if save_every and (epoch + 1) % save_every == 0 and save_dir:
                self.save_complete_model(os.path.join(save_dir, f"checkpoint_epoch_{epoch + 1}.pt"))
                # Rolling resume point.  Written alongside the epoch checkpoint so a
                # crash costs at most `save_every` epochs instead of the whole run.
                self._save_resume_state(
                    os.path.join(save_dir, "resume_state.pt"),
                    epoch=epoch,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    best_score=best_score,
                    plateau_ref=plateau_ref,
                    no_improvement_count=no_improvement_count,
                    global_batch=global_batch,
                    history=history,
                    best_model_state=best_model_state,
                )

            # Step LR scheduler (once per epoch) and log the new rate
            if scheduler is not None:
                scheduler.step()
                if verbose:
                    next_lr = optimizer.param_groups[0]['lr']
                    print(f"  LR now: {next_lr:.6g}")

            # Execute callbacks if provided
            if callbacks:
                for callback in callbacks:
                    callback(self, epoch, current_val_score)

        # Save final model
        if save_dir:
            self.save_complete_model(os.path.join(save_dir, "final_model.pt"))

        # Load best model if we have one and early stopping was used
        if best_model_state is not None and no_improvement_count > 0:
            self.load_state_dict(best_model_state)
            print(f"Loaded best model with score: {best_score:.4f}")

        # Add best score to history
        history['nan_batches'] = nan_guard.total
        history['epochs_run'] = max(epochs_run, start_epoch)
        history['best_score'] = best_score
        history['best_epoch'] = len(
            history['train_scores']) - no_improvement_count - 1 if no_improvement_count > 0 else len(
            history['train_scores']) - 1

        # Plot training performance if requested
        if plot_scores and plot_path:
            # Import here to avoid circular imports
            try:
                plot_vamp_scores(
                    history=history,
                    save_path=plot_path,
                    smoothing=smoothing,
                    title=f"VAMPNet Training Performance (lag={self.lag_time})"
                )
            except Exception as e:
                print(f"Warning: Could not create training plot: {e}")

        return history


    def quick_evaluate(self, data_loader, device=None, num_batches=10, verbose=True):
        """
        Quickly evaluate model performance by sampling batches from a data loader.

        Parameters
        ----------
        data_loader : DataLoader
            DataLoader providing batches of (x_t0, x_t1) time-lagged pairs
        device : torch.device, optional
            Device to use for evaluation
        num_batches : int, default=10
            Number of batches to evaluate and average
        verbose : bool, default=True
            Whether to print the validation score to console

        Returns
        -------
        float
            Average VAMP score across sampled batches, or None if evaluation fails
        """
        try:
            if data_loader is None or len(data_loader) == 0:
                return None

            # Set device if not provided
            if device is None:
                device = next(self.parameters()).device

            # Helper function to move batch to device
            def to_device(batch, device_):
                x_t0, x_t1 = batch
                return (x_t0.to(device_, non_blocking=True),
                    x_t1.to(device_, non_blocking=True))

            # Limit number of batches to data loader size
            num_batches = min(num_batches, len(data_loader))

            # Evaluate in eval mode with no grad.
            # Concatenate chi outputs across batches and score once on the full
            # tensor — mean(VAMP(batch_i)) is a biased, high-variance estimator.
            self.eval()
            chi_t0_chunks = []
            chi_t1_chunks = []

            iterator = iter(data_loader)

            with torch.no_grad():
                for i in range(num_batches):
                    try:
                        test_batch = next(iterator)
                    except StopIteration:
                        iterator = iter(data_loader)
                        test_batch = next(iterator)

                    test_t0, test_t1 = to_device(test_batch, device)

                    test_chi_t0, _ = self.forward(test_t0, apply_classifier=True)
                    test_chi_t1, _ = self.forward(test_t1, apply_classifier=True)

                    chi_t0_chunks.append(test_chi_t0)
                    chi_t1_chunks.append(test_chi_t1)

            self.train()

            if not chi_t0_chunks:
                if verbose:
                    print("\nNo batches were successfully evaluated")
                return None

            chi_t0_full = torch.cat(chi_t0_chunks, dim=0)
            chi_t1_full = torch.cat(chi_t1_chunks, dim=0)

            with torch.no_grad():
                full_loss = self.vamp_score.loss(chi_t0_full, chi_t1_full)
            score = -full_loss.item()

            if verbose:
                print(f"\nQuick validation ({len(chi_t0_chunks)} batches, "
                      f"{chi_t0_full.shape[0]} samples): VAMP score = {score:.4f}")

            return score

        except Exception as e:
            if verbose:
                print(f"\nError in quick validation: {str(e)}")
            return None

    def evaluate(self, data_loader, device=None):
        """
        Fully evaluate the model on the given data loader.

        Returns BOTH scoring methodologies side-by-side in a dict:

        - ``concat``       — VAMP score computed once on concatenated chi
                             from every batch (our default; unbiased
                             estimator, used for model selection).
        - ``perbatch_mean``, ``perbatch_std`` — per-batch VAMP scores
                             averaged across batches (biased, high-variance
                             estimator; matches Ghorbani 2022's training
                             code so reported numbers are directly
                             comparable to that paper and others using
                             the deeptime VAMPNet template).

        Both are computed from the same forward passes — no extra GPU
        cost.  See ``claude/VILLIN_REPRO_V10_LOG.md`` for the methodology
        audit and rationale.

        Note on bias: per-batch VAMP-2 with B << N has less-rank-deficient
        covariance estimates → larger 1/√σ_min → systematically larger
        ||K||_F² than the full-set estimate.  Concat is the more honest
        generalization estimate; perbatch_mean is the "paper-comparable"
        number.

        Parameters
        ----------
        data_loader : DataLoader
            DataLoader providing batches of (x_t0, x_t1) time-lagged pairs
        device : torch.device, optional
            Device to use for evaluation

        Returns
        -------
        dict | None
            ``{'concat': float, 'perbatch_mean': float, 'perbatch_std': float}``
            or ``None`` if the loader is empty.
        """
        if data_loader is None or len(data_loader) == 0:
            return None

        # Set device if not provided
        if device is None:
            device = next(self.parameters()).device

        # Helper function to move batch to device
        def to_device(batch, device_):
            x_t0, x_t1 = batch
            return (x_t0.to(device_, non_blocking=True),
                    x_t1.to(device_, non_blocking=True))

        self.eval()
        chi_t0_chunks = []
        chi_t1_chunks = []
        perbatch_scores = []

        with torch.no_grad():
            for test_batch in data_loader:
                test_t0, test_t1 = to_device(test_batch, device)

                test_chi_t0, _ = self.forward(test_t0, apply_classifier=True)
                test_chi_t1, _ = self.forward(test_t1, apply_classifier=True)

                chi_t0_chunks.append(test_chi_t0)
                chi_t1_chunks.append(test_chi_t1)

                # Per-batch VAMP — paper's methodology.  Cheap (4x4 SVD).
                batch_score = -self.vamp_score.loss(test_chi_t0, test_chi_t1)
                perbatch_scores.append(batch_score.item())

        # Return to training mode (even on empty-loader edge case below)
        self.train()

        if not chi_t0_chunks:
            return None

        chi_t0_full = torch.cat(chi_t0_chunks, dim=0)
        chi_t1_full = torch.cat(chi_t1_chunks, dim=0)

        with torch.no_grad():
            full_loss = self.vamp_score.loss(chi_t0_full, chi_t1_full)
        concat_score = -full_loss.item()

        perbatch_arr = np.asarray(perbatch_scores, dtype=np.float64)
        perbatch_mean = float(perbatch_arr.mean())
        perbatch_std = float(perbatch_arr.std()) if perbatch_arr.size > 1 else 0.0

        return {
            'concat': concat_score,
            'perbatch_mean': perbatch_mean,
            'perbatch_std': perbatch_std,
        }

