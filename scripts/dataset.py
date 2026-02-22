import torch
from sklearn.linear_model import LinearRegression

from torch.utils.data import Dataset

from PIL import Image
import os

# Информация о датафрейме
def describe_dataframe(dataframe, first_rows=10, last_rows=10):
    dataframe.describe()

    print("Описательная статистика")
    print(dataframe.describe())

    print()
    print(f"Первые {first_rows} строк")
    print(dataframe.head(first_rows))
    print()
    print(f"Последние {last_rows} строк")
    print(dataframe.tail(last_rows))

# Получить датафреймы для обучения и валидации
def get_train_val_df(data_frame, train_max_count=0, val_max_count=0):

    train_mask = data_frame.loc[:, "split"] == "train"
    val_mask = data_frame.loc[:, "split"] == "test"

    train_df = data_frame[train_mask]
    val_df = data_frame[val_mask]

    return train_df, val_df


# выполняет построение словаря ингредиентов
def build_dictionary(dataframe, column_name, separator=';'):
    dictionary = {}

    index = 0

    for _, row in dataframe.iterrows():
        items = row[column_name].split(separator)

        for item in items:
            key = item.strip()
            if key not in dictionary.keys():
                dictionary[key] = index
                index = index + 1

    return dictionary

# получает данные из датафрейма pandas
def get_data_from_dataframe(dataframe, ingredients_dict, split_value, separator=';'):

    # список массы блюда
    masses = []
    # список калорийностей блюд
    total_calories = []
    # список составов блюд
    structure_list = []
    # список имен файлов изображений блюд
    images_filenames = []

    for index, row in dataframe.iterrows():    
        if row["split"] != split_value:
            continue

        # масса блюда
        masses.append(float(row["total_mass"]))

        # калорийность блюда
        total_calories.append(float(row["total_calories"]))

        #  состав блюда по наличию ингредиентов
        ingredients = row["ingredients"].split(separator)
        
        structure = []
        for ingredient in ingredients:
            structure.append(ingredient.strip())

        structure_list.append(structure)

        # имена файлов изображений блюд
        dish_id = row["dish_id"]
        images_filenames.append(f"{dish_id}/rgb.png")

    # преобразовать списки в тензоры
    masses_tensor = torch.tensor(masses)
    total_calories_tensor = torch.tensor(total_calories)

    structure_size = len(ingredients_dict)
    structures_tensor = torch.zeros(len(structure_list), structure_size)
    
    for i in range(len(structure_list)):
        for ingredient_id in structure_list[i]:
            ingredient_index = ingredients_dict[ingredient_id]
            
            structures_tensor[i, ingredient_index] = 1.0

    return masses_tensor, total_calories_tensor, structures_tensor, images_filenames

# выполняет оценку калорийности ингредиентов -> тензор калорийности
def estimate_ingredients_calories(calories, ingredients_structure):

    y = calories.numpy()
    X = ingredients_structure.numpy()

    reg = LinearRegression(fit_intercept=False).fit(X, y)

    ingredients_calories = torch.tensor(reg.coef_)

    return ingredients_calories

# Класс для датасета
class DishesDataset(Dataset):
  def __init__(self, total_calories, dish_structures, root_dir, image_filenames, transforms):
    super(DishesDataset, self).__init__()
    self.total_calories = total_calories
    self.dish_structures = dish_structures
    self.transforms = transforms

    # загрузить изображения в память    
    self.images = []
    for image_filename in image_filenames:
        image_path = os.path.join(root_dir, image_filename)
        image = Image.open(image_path)
        self.images.append(image)

  def __len__(self):
    return len(self.total_calories)

  def __getitem__(self, idx):
    total_calories = self.total_calories[idx]

    transformed_image = self.transforms(self.images[idx])
    dish_structure = self.dish_structures[idx]
    
    return transformed_image, dish_structure, total_calories