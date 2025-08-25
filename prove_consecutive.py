import json
import argparse

def verificar_claves_consecutivas(archivo_json):
    try:
        with open(archivo_json, 'r') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                return False, "Error: Archivo JSON inválido"
    except FileNotFoundError:
        return False, "Error: Archivo no encontrado"

    if not isinstance(data, dict):
        return False, "El JSON no es un objeto/diccionario"

    numeros = []
    for clave in data.keys():
        # Verificar que sea string
        if not isinstance(clave, str):
            return False, f"Clave '{clave}' no es un string"
        
        # Verificar conversión a entero
        try:
            num = int(clave)
        except ValueError:
            return False, f"Clave '{clave}' no es un número entero"
        
        # Verificar formato exacto (sin ceros a la izquierda)
        if str(num) != clave:
            return False, f"Clave '{clave}' tiene formato inválido"
        
        numeros.append(num)

    if not numeros:
        return False, "El JSON está vacío"

    numeros_ordenados = sorted(numeros)
    esperado = list(range(numeros_ordenados[0], numeros_ordenados[-1] + 1))
    
    if numeros_ordenados != esperado:
        return False, f"Secuencia rota. Encontrado: {numeros_ordenados} Esperado: {esperado}"
    
    return True, f"Claves válidas ({len(numeros)} elementos, secuencia {numeros_ordenados[0]} a {numeros_ordenados[-1]})"


if __name__ == "__main__":

    archivo = "EXIST 2025 Dataset V0.3/EXIST 2025 Tweets Dataset/test/EXIST2025_test_clean.json"

    resultado, mensaje = verificar_claves_consecutivas(archivo)
    
    print(f"Archivo: {archivo}")
    print("Detalles:", mensaje)
    print("Resultado:", "VÁLIDO" if resultado else "INVÁLIDO")
    exit(0 if resultado else 1)