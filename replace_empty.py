import json

def replace_empty_lists_with_no(input_file, output_file=None):
    """
    Reemplaza las listas vacías en el campo 'value' por 'NO' en un archivo JSON.
    
    Args:
        input_file (str): Ruta del archivo JSON de entrada
        output_file (str, opcional): Ruta del archivo de salida. 
                                    Si no se especifica, sobreescribe el archivo original
    """
    # Cargar datos del archivo JSON
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Realizar las modificaciones
    for item in data:
        if isinstance(item['value'], list) and len(item['value']) == 0:
            item['value'] = "NO"
    
    # Determinar archivo de salida
    output_file = output_file or input_file
    
    # Guardar los cambios
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    
    print(f"Archivo modificado guardado en: {output_file}")

# Ejemplo de uso
if __name__ == "__main__":
    input_path = "exist2025_SantiMG/task3_3_hard_SantiMG_2.json"  # <-- Cambiar por tu ruta
    
    replace_empty_lists_with_no(input_path)