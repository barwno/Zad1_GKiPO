import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

FILE_NAME = "cytryny.jpg"

def clean_up_windows():
    plt.close('all')
    cv2.destroyAllWindows()

def wczytaj_obraz_lokalny():
    if not os.path.exists(FILE_NAME):
        print(f"BŁĄD: Plik '{FILE_NAME}' nie został znaleziony w bieżącym katalogu.")
        return None

    original_image = cv2.imread(FILE_NAME, cv2.IMREAD_COLOR)

    if original_image is None:
        print("BŁĄD: OpenCV nie mogło odczytać obrazu.")
        return None

    height, width = original_image.shape[:2]
    print(f"Wczytano pomyślnie. Rozmiar oryginalny: {width}x{height}")
    return original_image

def wyswietl_matplot(image_bgr, title, cmap=None):
    plt.figure(figsize=(8, 6))

    if len(image_bgr.shape) == 3:
        display_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    else:
        display_image = image_bgr
    plt.imshow(display_image, cmap=cmap)
    plt.title(title)
    plt.axis('off')
    plt.show()

def wyswietl_cv2(image, title):
    cv2.imshow(title, image)
    cv2.waitKey(0)
    cv2.destroyWindow(title)

def proste_przetwarzanie():
    clean_up_windows()

    # 1. Wczytanie obrazu
    original_image = wczytaj_obraz_lokalny()
    if original_image is None:
        return

    # 2. Wyświetlenie obrazu oryginalnego (używamy cv2)
    wyswietl_cv2(original_image, "1. Obraz Oryginalny")

    # 3. Zmiana rozdzielczości (zmniejszenie o 50%)
    height, width = original_image.shape[:2]
    new_dimensions = (width // 2, height // 2)
    resized_image = cv2.resize(original_image, new_dimensions, interpolation=cv2.INTER_AREA)
    wyswietl_cv2(resized_image, "2. Obraz Zmniejszony o 50%")

    # 4. Zmiana na Grayscale
    grayscale_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)

    # 5. Obrócenie obrazu o 90 stopni
    rotated_image = cv2.rotate(grayscale_image, cv2.ROTATE_90_CLOCKWISE)

    # 6. Wyświetlenie obrazu wynikowego (używamy Matplotlib)
    wyswietl_matplot(rotated_image, "3. Grayscale + Obrót", cmap='gray')

    # 7. Wyświetlenie macierzy obrazu (fragment)
    print("\n7. WYNIKOWA MACIERZ OBRAZU (fragment - pierwsze 10x10):")
    macierz_fragment = rotated_image[:10, :10]
    print(macierz_fragment)

# Uruchomienie programu
if __name__ == "__main__":
    proste_przetwarzanie()
    clean_up_windows()