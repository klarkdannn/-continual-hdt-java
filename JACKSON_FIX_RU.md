# Исправление загрузки LongMemEval для Jackson 3

## Причина

Файл `longmemeval_s_cleaned.json` является одним JSON-массивом из 500 объектов. В Jackson 3 `DeserializationFeature.FAIL_ON_TRAILING_TOKENS` включён по умолчанию. При потоковом чтении массива вызов `ObjectMapper.readTree(parser)` для отдельного объекта проверяет, что после объекта больше нет токенов. Следующий объект массива воспринимается как недопустимый trailing token, хотя он является корректным следующим элементом массива.

## Исправление

`LongMemEvalLoader` теперь создаёт отдельный `ObjectReader` с отключённой проверкой trailing tokens только при чтении одного элемента массива. Сам верхнеуровневый документ продолжает проверяться целиком: после закрытия `]` проверяется отсутствие дополнительных токенов.

Это не меняет формат датасета и не отключает проверку целостности всего JSON.

## Изменённые файлы

- `src/main/java/edu/hdt/context/data/LongMemEvalLoader.java`
- `src/test/java/edu/hdt/context/data/LongMemEvalLoaderStreamingTest.java`

Добавлены тесты: чтение двух объектов внутри одного JSON-массива при включённом `FAIL_ON_TRAILING_TOKENS`, а также отклонение содержимого после верхнеуровневого массива.

## Проверка на Mac

```bash
mvn test
./scripts/run_5to10_min_check.sh
```

Не запускайте одновременно два benchmark job.
