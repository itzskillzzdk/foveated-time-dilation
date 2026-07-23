import numpy as np
import cv2

class ElasticBuffer:
    def __init__(self, capacity: int, frame_shape: tuple):
        """
        Initialise un buffer circulaire.
        
        Args:
            capacity: Nombre de frames stockées (ex: 240 pour 2 sec à 120 fps)
            frame_shape: Shape NumPy de la frame (H, W, Channels)
        """
        self.capacity = capacity
        # Pré-allocation mémoire pour éviter les latences de garbage collection
        self.buffer = np.zeros((capacity, *frame_shape), dtype=np.uint8)
        
        # Pointeurs
        self.write_idx = 0
        self.read_idx = 0.0 # Float pour permettre une lecture sous-pixel temporelle (interpolation)
        
        # Poids de l'équation de vitesse élastique
        self.alpha_movement = 0.05 # Impact du mouvement (freine la lecture)
        self.beta_catchup = 0.02   # Force de rappel élastique (accélère la lecture)
        self.base_speed = 1.0      # Vitesse nominale
    
    def write_frame(self, frame: np.ndarray):
        """
        Appelé par le thread de capture à chaque nouvelle frame de la caméra.
        Avance le pointeur d'écriture.
        """
        self.buffer[self.write_idx] = frame
        self.write_idx = (self.write_idx + 1) % self.capacity
    
    def _get_delay(self) -> float:
        """Calcule le retard actuel du lecteur par rapport à l'écriture."""
        delay = (self.write_idx - self.read_idx) % self.capacity
        # On ne veut pas que le retard dépasse la capacité (buffer overflow)
        return min(delay, self.capacity - 1)
    
    def read_frame(self, movement_magnitude: float) -> np.ndarray:
        """
        Appelé par le thread de rendu.
        Calcule la nouvelle vitesse, met à jour le pointeur de la lecture et renvoie l'image.
        """
        delay = self._get_delay()
        
        # Si le buffer déborde (le lecteur est trop lent), on force le rattrapage
        if delay >= self.capacity - 2:
            self.read_idx = float((self.write_idx - 1) % self.capacity)
            delay = 1.0
        
        # Équation dynamique : Sp = 1.0 - (alpha * Mouvement) + (beta * Retard)
        # On s'assure que la vitesse de lecture reste positive (min 0.1 pour avancer quand même un peu)
        speed = max(0.1, self.base_speed - (self.alpha_movement * movement_magnitude) + (self.beta_catchup * delay))
        
        # Avance le pointeur de lecture
        self.read_idx = (self.read_idx + speed) % self.capacity
        
        # Interpolation Temporelle
        # Si read_idx est par exemple 4.7, on mixe 30% de l'index 4 et 70% de l'index 5
        idx_lower = int(np.floor(self.read_idx))
        idx_upper = (idx_lower + 1) % self.capacity
        weight = self.read_idx - idx_lower
        
        frame_lower = self.buffer[idx_lower]
        frame_upper = self.buffer[idx_upper]
        
        # On utilise addWeighted pour fondre le frames
        blended_frame = cv2.addWeighted(frame_upper, weight, frame_lower, 1.0 - weight, 0)
        
        return blended_frame