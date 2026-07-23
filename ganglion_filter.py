import numpy as np
import cv2

class GanglionFilter:
    def __init__(self, frame_shape: tuple, fovea_center: tuple = None, compression_factor: float = 0.5):
        """
        frame_shape: (H, W, Channels)
        fovea_center: (x,y) du regarde. Par défaut, le centre géométrique.
        compression_factor: Définit la taille du buffer log-oplaire. Plus il est bas, plus la périphérie sera dégradée.
        """
        self.h, self.w = frame_shape[:2]
        
        # Le centre de la fovéa
        self.center = fovea_center if fovea_center else (self.w // 2, self.h // 2)
        
        # Le rayon maximum pour englober toute l'image (diagonale)
        # R = sqrt(dx^2 + dy^2)
        dx = max(self.center[0], self.w - self.center[0])
        dy = max(self.center[1], self.h - self.center[1])
        self.max_radius = np.sqrt(dx**2 + dy**2)
        
        # --- Le "Curseur Biologique" ---
        # dsize détermine la résolution de l'espace log-polaire
        # Une largeur plus faible réduit la résolution raidale (perte en périphérie)
        # Une hauteur plus faible réduit la résolution angulaire.
        polar_w = int(self.max_radius * compression_factor)
        polar_h = int(self.max_radius * np.pi * compression_factor)
        self.dsize = (polar_w, polar_h)
        
    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Applique l'aller-retour log-polaire pour dégrader la périphérie."""
        # 1. Forward transform (Compression spatiale)
        # Les pixels éloignés du centre sont écrasés dans un petit espace mémoire
        polar_img = cv2.warpPolar(
            frame,
            self.dsize,
            self.center,
            self.max_radius,
            cv2.WARP_POLAR_LOG | cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS
        )
        
        # 2. Inverse transform (Reconstruction)
        # La périphérie perd ses détails (flou), le centre est préservé
        perceptual_frame = cv2.warpPolar(
            polar_img,
            (self.w, self.h),
            self.center,
            self.max_radius,
            cv2.WARP_POLAR_LOG | cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS
        )
        
        return perceptual_frame