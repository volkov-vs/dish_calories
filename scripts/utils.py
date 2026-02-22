import pandas as pd
import torch
from torch import nn
from torchvision.models import efficientnet_b0

from scripts.dataset import build_dictionary, get_data_from_dataframe, estimate_ingredients_calories, DishesDataset

from torchvision.transforms.v2 import RandomRotation, RandomHorizontalFlip, RandomVerticalFlip, Compose, Resize, ToTensor, Normalize
from torchvision.transforms.v2 import ToTensor, Normalize
from torch.utils.data import DataLoader

from datetime import datetime

import torch.optim as optim
from tqdm import tqdm
import gc

class CaloriesModel(nn.Module):
    def __init__(self, classes_number, device):
        super().__init__()

        self.image_model = efficientnet_b0(weights='IMAGENET1K_V1')
        #model_name = "efficientnet_b0" # имя модели для имени файла

        # замена слоя
        classifier = nn.Linear (in_features=1280, out_features=classes_number, bias=True) # для модели b0

        self.image_model.classifier = classifier

        # перенос модели на устройство обучения
        self.image_model = self.image_model.to(device=device)

        # Заморозка слоёв модели
        for param in self.image_model.parameters():
            param.requires_grad = False

        # Разморозка полносвязного слоя classifier
        for param in self.image_model.classifier.parameters():
            param.requires_grad = True 

    def forward(self, input):        
        return self.image_model(input)

# выполняет расчет средней абсолютной ошибки по батчу
def calculate_absolute_error(total_calories, ingredients_calories, ingredient_probabilities):
    
    absolute_error = 0

    if total_calories.shape[0] > 1:
        
        for i in range(total_calories.shape[0]):
            expected_calories = 0
            for j in range(ingredients_calories.shape[0]):
                expected_calories += ingredients_calories[j] * ingredient_probabilities[i, j]

            absolute_error += abs(total_calories[i].item() - expected_calories.item())
        
        absolute_error = absolute_error / total_calories.shape[0]

    else:
        expected_calories = ingredients_calories * ingredient_probabilities

        absolute_error = abs(total_calories - expected_calories)

    return absolute_error

# Процедура обучения для одной эпохи
def train_one_epoch(epoch_index, model, train_loader, device, optimizer, criterion, ingredients_calories):
    
    running_loss = 0.
    last_loss = 0.
    abs_error = 0.

    ingredients_calories = ingredients_calories.to(device)
    
    for item in tqdm(train_loader, desc=f"Train epoch {epoch_index + 1}"):
        # Извлечение батча
        inputs, labels, target = item[0], item[1], item[2]
        
        # перенос данных на устройство обучения
        inputs = inputs.to(device)
        labels = labels.to(device)

        # Обнуление градиентов
        optimizer.zero_grad()

        # Прямое распространение
        outputs = model(inputs)

        # Подсчёт ошибки
        loss = criterion(outputs, labels)

        # Обратное распространение
        loss.backward()

        # Обновление весов
        optimizer.step()

        # Суммирование ошибки за последние 20 батчей
        running_loss += loss.item()

        # накопление абсолютной ошибки
        abs_error += calculate_absolute_error(target, ingredients_calories, outputs)

    # освобождение памяти
    if device == "cuda":
        torch.cuda.empty_cache()

    gc.collect()

    return running_loss / len(train_loader), abs_error / len(train_loader)


def train(config):
    #--------------------------------------------------------------------------------------------------
    #! Этап 1. Загрузка и подготовка данных
    
    dishes_df = pd.read_csv(config.DISHES_FILE)
    ingredients_dict = build_dictionary(dishes_df, "ingredients")

    # загрузка обучающих данных
    masses_train, total_calories_train, structures_train, images_filenames_train = get_data_from_dataframe(dishes_df, ingredients_dict, split_value="train")

    # загрузка тестовых данных
    masses_val, total_calories_val, structures_val, images_filenames_val = get_data_from_dataframe(dishes_df, ingredients_dict, split_value="test")

    # оценка калорийности ингредиентов для обучающих данных
    est_calories_train = estimate_ingredients_calories(total_calories_train, structures_train)
    # оценка калорийности ингредиентов для тестовых данных
    est_calories_val = estimate_ingredients_calories(total_calories_val, structures_val)

    #--------------------------------------------------------------------------------------------------
    #! Этап 2. Создание датасета

    # преобразования обучающего датасета
    train_transforms = Compose([
        Resize((224,224)),   # для модели b0
        #Resize((384, 384)), # для модели b4
        RandomHorizontalFlip(p=config.RANDOM_HORIZONTAL_FLIP),
        RandomVerticalFlip(p=config.RANDOM_VERTICAL_FLIP),
        RandomRotation([-config.RANDOM_ROTATION, config.RANDOM_ROTATION]),
        ToTensor(),
        Normalize((0.5,), (0.5,))
    ])

    # преобразования тестового датасета
    val_transforms = Compose([
        Resize((224,224)),   # для модели b0
        #Resize((384, 384)), # для модели b4
        ToTensor(),
        Normalize((0.5,), (0.5,))
    ])

    # преобразование датасетов
    print("Создание обучающего датасета")
    begin = datetime.now()
    train_dataset = DishesDataset(total_calories_train, structures_train, 
                              config.ROOT_IMAGES_DIR, images_filenames_train, train_transforms)
    duration = datetime.now() - begin
    print("Продолжительность создания датасета: ", duration)

    print("Создание тестового датасета")
    begin = datetime.now()
    val_dataset = DishesDataset(total_calories_val, structures_val, 
                              config.ROOT_IMAGES_DIR, images_filenames_val, val_transforms)
    duration = datetime.now() - begin
    print("Продолжительность создания датасета: ", duration)
    print()

    # количество классов для обучения = размер словаря ингредиентов
    train_classes_number = len(ingredients_dict)

    print("Создание объектов DataLoader")

    batch_size = config.BATCH_SIZE

    begin = datetime.now()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    duration = datetime.now() - begin
    print("Продолжительность создания объектов DataLoader: ", duration)
    print()

    #--------------------------------------------------------------------------------------------------
    #! Этап 3. Объявление модели

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CaloriesModel(train_classes_number, device)
    print("Количество параметров:", sum(p.numel() for p in model.parameters()))

    #--------------------------------------------------------------------------------------------------
    #! Этап 4. Обучение модели и валидация
    # 
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.CLASSIFIER_LR)

    best_vloss = 1e5

    begin = datetime.now()

    for epoch in range(config.EPOCHS):
    
        # перевод модели в режим обучения
        model.train(True)
    
        # Эпохи обучения (подсчёта средней функции потерь)
        avg_loss, train_mae = train_one_epoch(epoch, model, train_loader, device, optimizer, criterion, est_calories_train)

        # перевод модели в режим валидации
        model.eval()
    
        running_vloss = 0.0
        val_mae = 0
    
        # Валидация
        with torch.no_grad():
            val_igredients_calories = est_calories_val.to(device=device)

            for item in tqdm(val_loader, desc=f"Validation epoch {epoch + 1}"):
            
                vinputs, vlabels, vtargets = item[0], item[1], item[2]        
            
                # перенос данных на устройство обучения
                vinputs = vinputs.to(device)
                vlabels = vlabels.to(device)

                voutputs = model(vinputs)
                vloss = criterion(voutputs, vlabels)
            
                running_vloss += vloss

                # накопление абсолютной ошибки
                val_mae += calculate_absolute_error(vtargets, val_igredients_calories, voutputs)

            avg_vloss = running_vloss / len(val_loader)
            val_mae = val_mae / len(val_loader)
    
        # код сохранения лучшей модели
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            model_path = f"models/dish_calories_b0_{epoch}.pt"
        
            torch.save(model.state_dict(), config.SAVE_MODEL_PATH)

        print(f"В конце эпохи ошибка train {avg_loss}, ошибка val {avg_vloss}")
        print(f"В конце эпохи MAE train {train_mae}, MAE val {val_mae}")

    duration = datetime.now() - begin
    print("Продолжительность обучения: ", duration)
    