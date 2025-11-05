import numpy as np


#  DEFINIR VALORES DE SENSORES SIN NORMALIZAR

print("="*60)
print(" VALORES ORIGINALES DE LOS SENSORES")
print("="*60)

# Valores originales de los sensores
temperatura_celsius = 80  # °C
voltaje_volts = 2         # V

# Rangos de operación de los sensores
temp_min, temp_max = 0, 100    # Temperatura: 0°C a 100°C
volt_min, volt_max = 0, 5      # Voltaje: 0V a 5V

print(f"Temperatura: {temperatura_celsius}°C")
print(f"Voltaje: {voltaje_volts}V")
print(f"\nRangos de operación:")
print(f"  - Temperatura: [{temp_min}°C, {temp_max}°C]")
print(f"  - Voltaje: [{volt_min}V, {volt_max}V]")

# NORMALIZACIÓN DE LAS ENTRADAS

print("\n" + "="*60)
print("NORMALIZACIÓN (Min-Max Scaling)")
print("="*60)

# Fórmula de normalización: x_norm = (x - min) / (max - min)
temp_norm = (temperatura_celsius - temp_min) / (temp_max - temp_min)
volt_norm = (voltaje_volts - volt_min) / (volt_max - volt_min)

# Vector de entradas normalizado
x = np.array([temp_norm, volt_norm])

print(f"Fórmula: x_norm = (x - min) / (max - min)")
print(f"\nTemperatura normalizada: {temp_norm:.4f}")
print(f"Voltaje normalizado: {volt_norm:.4f}")
print(f"\nVector de entradas normalizado x = {x}")

# CONFIGURACIÓN DE LA RED NEURONAL
print("\n" + "="*60)
print("CONFIGURACIÓN DE LA RED NEURONAL")
print("="*60)

# Número de neuronas
n_neuronas = 6
n_entradas = 2

print(f"Número de neuronas: {n_neuronas}")
print(f"Número de entradas: {n_entradas}")

# Inicialización de pesos (aleatorios pequeños)
np.random.seed(42)  # Para reproducibilidad
w = np.random.randn(n_neuronas, n_entradas) * 0.5

# Inicialización de sesgos (en ceros)
b = np.zeros(n_neuronas)

print(f"\nMatriz de pesos W: shape {w.shape}")
print(w)
print(f"\nVector de sesgos b: shape {b.shape}")
print(b)


# PROPAGACIÓN HACIA ADELANTE

print("\n" + "="*60)
print("PROPAGACIÓN HACIA ADELANTE")
print("="*60)

# Cálculo: z = W · x + b
z = np.dot(w, x) + b

print(f"Fórmula: z = W · x + b")
print(f"\nResultado z (salida lineal):")
print(z)


# APLICACIÓN DE FUNCIÓN DE ACTIVACIÓN

print("\n" + "="*60)
print("FUNCIÓN DE ACTIVACIÓN (ReLU)")
print("="*60)

# Función ReLU: a = max(0, z)
a = np.maximum(0, z)

print(f"Fórmula: a = max(0, z)")
print(f"\nSalida activada a:")
print(a)

print("\n" + "="*60)
print("ANÁLISIS DE RESULTADOS")
print("="*60)

print(f"\nNúmero de neuronas activadas: {np.sum(a > 0)}/{n_neuronas}")
print(f"Valor promedio de activación: {np.mean(a):.4f}")
print(f"Valor máximo de activación: {np.max(a):.4f}")

# Detalle por neurona
print("\nDetalle por neurona:")
for i in range(n_neuronas):
    estado = "ACTIVA" if a[i] > 0 else "INACTIVA"
    print(f"  Neurona {i+1}: z={z[i]:8.4f} → a={a[i]:8.4f} [{estado}]")


# COMPARACIÓN: NORMALIZADO VS NO NORMALIZADO

print("\n" + "="*60)
print("COMPARACIÓN (Normalizado vs No Normalizado)")
print("="*60)

# Cálculo con valores sin normalizar
x_sin_norm = np.array([temperatura_celsius, voltaje_volts])
z_sin_norm = np.dot(w, x_sin_norm) + b
a_sin_norm = np.maximum(0, z_sin_norm)

print("\nCON NORMALIZACIÓN:")
print(f"  Entrada: {x}")
print(f"  Rango de salidas: [{np.min(a):.4f}, {np.max(a):.4f}]")

print("\nSIN NORMALIZACIÓN:")
print(f"  Entrada: {x_sin_norm}")
print(f"  Rango de salidas: [{np.min(a_sin_norm):.4f}, {np.max(a_sin_norm):.4f}]")

print("\n" + "="*60)
print("CONCLUSIÓN")
print("="*60)
print("La normalización mantiene las salidas en un rango controlado,")
print("lo que facilita el entrenamiento y mejora la estabilidad numérica.")
print("="*60)