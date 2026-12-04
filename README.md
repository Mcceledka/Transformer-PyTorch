# Transformer-PyTorch: Сборка Трансформера с нуля

## 📌 О проекте
Это учебный проект по воссозданию архитектуры **Трансформера** (на основе статьи «Attention is All You Need») на PyTorch. Цель — понять, как работает механизм Self-Attention под капотом, а не просто использовать готовые библиотеки.

## 🧠 Что реализовано
- Токенизация текста и создание словаря.
- Слой эмбеддингов для слов (`nn.Embedding`).
- Позиционное кодирование (Positional Encoding).
- Механизм многоголового внимания (`nn.MultiheadAttention`).
- Вывод матрицы весов внимания для анализа.

## 🛠 Стек
- Python 3.x
- PyTorch
- NumPy

## 🚀 Как запустить
1. Клонируйте репозиторий: `git clone https://github.com/Mcceledka/Transformer-PyTorch.git`
2. Установите зависимости: `pip install -r requirements.txt`
3. Запустите скрипт: `python pythorch.py`

## 🎯 Планы по развитию
- Добавить слой Feed-Forward Network.
- Реализовать полный Transformer Block с Layer Normalization и Skip Connections.
- Написать цикл обучения для предсказания следующего слова.

## 👤 Автор
[Mcceledka](https://github.com/Mcceledka)
