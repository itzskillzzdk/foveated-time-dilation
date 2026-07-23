import numpy as np
import cv2

class FovealBlender:
    def __init__(self, frame_shape: tuple, center: tuple = None, fovea_radius: float = 200.0, falloff: float = 0.05):
        """
        frame_shape: (H, W, Channels)
        foveal_radius: Rayon (R) en pixels de la zone temps réel.
        falloff: Pente de la sigmoïde (k). Ex: 0.05 pour un dégradé très doux, 0.5 pour un bord net.
        """
        h, w = frame_shape[:2]
        cx, cy = center if center else (w // 2, h // 2)
        
        # 1. Création d'une grille de coordonnées 2D
        X, Y = np.meshgrid(np.arange(w), np.arange(h))
        
        # 2. Calcul des distances euclidiennes depuis le centre
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
        
        # 3. Application de la Sigmoïde pour obtenir des valeurs entre 0.0 et 1.0
        # On utilise np.clip pour éviter les overflow sur l'exponentielle
        mask_2d = 1.0 / (1.0 + np.exp(np.clip(falloff * (dist - fovea_radius), -20, 20)))
        
        # 4. Formatage pour la diffusion (Broadcasting) sur les 3 canaux (RGB)
        # mask_shape devient (H, W, 1)
        self.mask = np.expand_dims(mask_2d, axis=2).astype(np.float32)
        self.inv_mask = 1.0 - self.mask
    
    def blend(self, fovea_frame: np.ndarray, peripheral_frame: np.ndarray) -> np.ndarray:
        """ Fusionne le flux temps réel (fovéa) et le flux ralenti (pérphérie). """
        # Conversion en float32 indispensable pour la multiplication fractionnaire
        f_float = fovea_frame.astype(np.float32)
        p_float = peripheral_frame.astype(np.float32)
        
        # Opération de compositing alpha vectorisée
        blended = (f_float * self.mask) + (p_float * self.inv_mask)
        
        # Retour au format image standard
        return blended.astype(np.uint8)
       