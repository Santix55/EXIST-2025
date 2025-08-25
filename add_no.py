import json



def main(path_predict, path_test):
    
    with open(path_predict, "r", encoding="utf-8") as archivo1:
        predict_obj = json.load(archivo1)
    
    with open(path_test, "r", encoding="utf-8") as archivo2:
        test_obj = json.load(archivo2)

    min_key = int(min(test_obj.keys()))
    max_key = int(min(test_obj.keys()))

    predict_obj_idx = 0
    for i in range(min_key, max_key+1):
        if str(i) in test_obj:
            if str(predict_obj[predict_obj_idx]["id"]) != str(i):
                predict_obj.insert(
                    predict_obj_idx,{
                        "test_case": "EXIST2025",
                        "id": str(i),
                        "value": "NO"
                    }
                )
                print(f"{predict_obj_idx} añadido")
                predict_obj_idx += 1

    with open("results con no.json", "w", encoding="utf-8") as archivo:
        json.dump(predict_obj, archivo, indent=4)  # indent=4 mejora la legibilidad

    print("fichero guardado")


if __name__ == "__main__":
    main("/home/santix55/Documentos/Master/ALC/lab4/task_sexism_categoritzation/results12.json",
         "EXIST 2025 Dataset V0.3/EXIST 2025 Tweets Dataset/test/EXIST2025_test_clean.json")