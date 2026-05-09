import numpy as np

class MarsHabitat:
    def __init__(self):
        self.o2_level = 21.0  # Porcentaje inicial
        self.co2_level = 0.04 # Porcentaje inicial
        self.lead_toxicity = 100 # Unidades de Pb+2 en el regolito
        self.fungi_activity = 0.1 # Nivel de simbiosis (0 a 1)
        self.biomass_health = 1.0 # Salud de la planta (0 a 1)

    def update_physics(self, ai_action):
        # 1. Los humanos consumen O2 y producen CO2
        self.o2_level -= 0.05
        self.co2_level += 0.05
        
        # 2. El hongo procesa el plomo según la acción de la IA
        if ai_action == "ESTIMULAR_HONGO":
            self.fungi_activity = min(1.0, self.fungi_activity + 0.1)
            self.lead_toxicity -= 5 * self.fungi_activity
        
        # 3. La planta produce O2 basado en su salud y nivel de CO2
        # Relación simplificada: Fotosíntesis
        if self.biomass_health > 0.5:
            production = 0.08 * (self.co2_level / 0.04) * self.fungi_activity
            self.o2_level += production
            self.co2_level -= production
            
        # 4. El plomo daña la planta si no se controla
        self.biomass_health -= (self.lead_toxicity / 1000)

    def get_status(self):
        return f"O2: {self.o2_level:.2f}% | CO2: {self.co2_level:.4f}% | Pb: {self.lead_toxicity:.1f}"

# Ejemplo de bucle de simulación
habitat = MarsHabitat()
for minute in range(10):
    # Aquí es donde entraría tu CNN a analizar una imagen y decidir la acción
    decision = "ESTIMULAR_HONGO" if habitat.lead_toxicity > 50 else "MANTENER"
    habitat.update_physics(decision)
    print(f"Min {minute}: {habitat.get_status()}")