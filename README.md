# kNN Benchmark

Когда для поиска ближайших соседей стоит строить дерево, а когда быстрее перебрать все точки? Здесь сравниваются три точных метода из scikit-learn: **полный перебор (brute force), KD-tree и Ball-tree**.

*English summary is [below](#english).*

## Главный результат

Деревья сильно выигрывают на данных малой размерности, но проигрывают перебору, когда признаков становится много.

![Влияние размерности](results/dimensions.png)

Медиана времени поиска 5 соседей для 500 запросов, мс (n = 20 000):

| Размерность d | Brute force | KD-tree | Ball-tree |
|---:|---:|---:|---:|
| 2 | 21,2 | **1,0** | 1,9 |
| 4 | 22,3 | **2,6** | 5,2 |
| 8 | 36,4 | **14,6** | 22,2 |
| 12 | **26,7** | 92,7 | 113,5 |
| 16 | **32,3** | 257,3 | 160,4 |
| 32 | **32,0** | 658,2 | 437,4 |
| 64 | **68,1** | 1351,8 | 712,7 |

Причина в «проклятии размерности»: при большом d расстояния до точек становятся похожими, дерево почти не может отбросить лишние ветви и обходит большую часть узлов, тратя время ещё и на сам обход.

При малой размерности (d = 4) преимущество деревьев растёт вместе с объёмом данных:

![Влияние объёма данных](results/sizes.png)

## Эксперименты

| Скрипт | Данные | Что проверяется |
|---|---|---|
| `research/knn_breast_cancer.py` | Breast Cancer Wisconsin, 569 объектов, 30 признаков | Качество и время классификации при k = 1, 5, 15, 25, две метрики |
| `research/knn_dimensions.py` | Синтетические, равномерное распределение | Влияние размерности и числа точек на время поиска |

Первый эксперимент лёг в основу моей работы, опубликованной в [сборнике республиканской студенческой конференции, часть 1, с. 297](https://www.kstu.kz/wp-content/uploads/2025/11/Respublikaly-Studenttik-Konferentsiya-ZHina-y-1-B-LIM.pdf) (КарТУ, PDF). Второй добавлен в декабре 2026 года и в публикацию не входил.

На Breast Cancer все три метода дают одинаковые accuracy и F1 при одинаковых k и метрике: они точные и находят одних и тех же соседей. Поэтому выбор метода здесь влияет на скорость, а не на качество. Выборка маленькая, время составляет единицы миллисекунд и заметно меняется между запусками, так что выводы о скорости лучше делать по второму эксперименту.

## Как измерялось

- Все методы работают на одних и тех же данных с фиксированным seed.
- Во втором эксперименте всё считается в одном потоке, чтобы перебор не получал преимущество за счёт параллельных вычислений.
- Перед замером один прогрев, затем 7 повторов. В таблице медиана, минимум и максимум есть в CSV.
- Скрипт сверяет расстояния всех методов и останавливается, если они разошлись.

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python research/knn_breast_cancer.py
python research/knn_dimensions.py
```

В Docker, с сохранением результатов в папку `results`:

```bash
docker build -t knn-benchmark .
docker run --rm -v "$(pwd)/results:/app/results" knn-benchmark
docker run --rm -v "$(pwd)/results:/app/results" knn-benchmark python research/knn_dimensions.py
```

Тесты:

```bash
pip install pytest
pytest
```

## Ограничения

- Результаты получены на виртуальной машине с 2 ядрами Intel Xeon 2,3 ГГц. На другом компьютере числа будут другими. При повторном запуске точка, где перебор обгоняет деревья, смещалась: при d = 8 методы близки, при d ≥ 12 перебор стабильно быстрее.
- Равномерные данные неудобны для деревьев. У реальных данных признаки часто связаны, и деревья могут оставаться выгодными при большем d.
- Параметр `leaf_size` не подбирался, приближённые методы (HNSW, FAISS) не рассматривались.

## English

A reproducible benchmark of three exact nearest-neighbour search methods in scikit-learn: brute force, KD-tree and Ball-tree.

On 20,000 uniformly distributed points, KD-tree was roughly 10 to 20 times faster than brute force at d = 2 (two runs), the methods were close at d = 8, and brute force was consistently faster from d = 12 upwards. All methods are exact, so on the Breast Cancer Wisconsin dataset they give identical accuracy and F1. Timings use a single thread and the median of 7 runs; absolute values depend on hardware.

The Breast Cancer experiment is the basis of my student paper, published in the [proceedings of the Republican Student Conference, part 1, p. 297](https://www.kstu.kz/wp-content/uploads/2025/11/Respublikaly-Studenttik-Konferentsiya-ZHina-y-1-B-LIM.pdf) (PDF, in Russian). The dimensionality experiment was added in December 2026 and is not part of that publication.
