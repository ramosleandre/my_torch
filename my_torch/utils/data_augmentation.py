# -*- coding: utf-8 -*-
"""
Data Augmentation for chess positions
"""

import numpy as np


def flip_horizontal(board_tensor):
    """
    Flip board horizontally (mirror)

    Pour les echecs: a1 <-> h1, a2 <-> h2, etc.
    Utile car une position et son miroir ont souvent le meme statut (check/checkmate)

    Args:
        board_tensor: (768,) or (12, 8, 8)

    Returns:
        Flipped tensor
    """
    # Reshape to 12x8x8 if needed
    original_shape = board_tensor.shape
    if len(original_shape) == 1:
        board = board_tensor.reshape(12, 8, 8)
    else:
        board = board_tensor

    # Flip each plane horizontally (left-right)
    flipped = board[:, :, ::-1].copy()

    # Restore original shape
    if len(original_shape) == 1:
        return flipped.reshape(-1)
    return flipped


def rotate_180(board_tensor):
    """
    Rotate board 180 degrees

    Pour les echecs: inverse le plateau (a1 -> h8, h8 -> a1)
    ET inverse les couleurs des pieces (blanc <-> noir)

    Args:
        board_tensor: (768,) or (12, 8, 8)

    Returns:
        Rotated tensor with colors swapped
    """
    original_shape = board_tensor.shape
    if len(original_shape) == 1:
        board = board_tensor.reshape(12, 8, 8)
    else:
        board = board_tensor

    # Rotate 180 degrees (equivalent to flip both axes)
    rotated = np.zeros_like(board)

    # Swap white pieces (0-5) with black pieces (6-11)
    # and rotate positions
    for i in range(6):
        # White pieces become black pieces (rotated)
        rotated[i + 6] = np.rot90(board[i], k=2)
        # Black pieces become white pieces (rotated)
        rotated[i] = np.rot90(board[i + 6], k=2)

    if len(original_shape) == 1:
        return rotated.reshape(-1)
    return rotated


def add_noise(board_tensor, noise_level=0.01):
    """
    Add small random noise to the tensor

    Ajoute un petit bruit pour regulariser le modele
    N'a pas de sens "echecs" mais aide a la generalisation

    Args:
        board_tensor: (768,) or (12, 8, 8)
        noise_level: Amplitude du bruit

    Returns:
        Tensor with noise added
    """
    noise = np.random.randn(*board_tensor.shape) * noise_level
    return board_tensor + noise


def augment_batch(X, y, augmentation_factor=2):
    """
    Augmente un batch de donnees

    Pour chaque position:
    1. Garde l'original
    2. Ajoute flip horizontal (meme label)
    3. Optionnel: rotation 180 (inverse label si couleur dans label)

    Args:
        X: (N, 768) array of positions
        y: (N,) array of labels
        augmentation_factor: Combien de fois augmenter (1=pas d'augmentation, 2=double, etc)

    Returns:
        X_aug, y_aug: Donnees augmentees
    """
    if augmentation_factor <= 1:
        return X, y

    X_list = [X]
    y_list = [y]

    # Flip horizontal (meme label)
    if augmentation_factor >= 2:
        X_flipped = np.array([flip_horizontal(x) for x in X])
        X_list.append(X_flipped)
        y_list.append(y)

    # Add small noise (meme label)
    if augmentation_factor >= 3:
        X_noisy = add_noise(X.copy(), noise_level=0.005)
        X_list.append(X_noisy)
        y_list.append(y)

    # Rotate 180 (ATTENTION: label reste le meme car check/checkmate ne depend pas de la couleur)
    if augmentation_factor >= 4:
        X_rotated = np.array([rotate_180(x) for x in X])
        X_list.append(X_rotated)
        y_list.append(y)

    X_aug = np.concatenate(X_list, axis=0)
    y_aug = np.concatenate(y_list, axis=0)

    return X_aug, y_aug


def augment_dataset_file(input_file, output_file, augmentation_factor=2):
    """
    Augmente un fichier dataset complet

    Lit le fichier, applique augmentation, sauvegarde

    Args:
        input_file: Fichier d'entree
        output_file: Fichier de sortie
        augmentation_factor: Facteur d'augmentation
    """
    from .dataset import load_dataset

    print(f"Loading {input_file}...")
    X, y = load_dataset(input_file)

    print(f"Original size: {len(X)} samples")
    print(f"Augmenting with factor {augmentation_factor}...")

    X_aug, y_aug = augment_batch(X, y, augmentation_factor)

    print(f"Augmented size: {len(X_aug)} samples")

    # Sauvegarder (necessite de reconstruire les FEN strings - pas trivial)
    # Pour simplifier, on retourne juste les arrays
    return X_aug, y_aug
