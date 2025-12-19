# Spam Classifier using Naive Bayes Classification Algorithm

## A somewhat functional Email classifier 

This project is an example that shows one of the many practical use of Naive Bayes classification algorithm. Every part of this project is a sample code which can be easily replicated. The way this classifier was built is a really primitive method and it may not live up to today's standards.

## How it works!!
Here i will try to explain what is actually going on with some Diagrams and text ofc.

### CountVectorizer
The `CountVectorizer` is a text vectorization tool in scikit-learn where it converts a collection of text documents to a matrix of token counts.

If you do not provide an a-priori dictionary and you do not use an analyzer that does some kind of feature selection then the number of features will be equal to the vocabulary size found by analyzing the data.

Here we will see how it works.
```
documents = [
    "I love apple",
    "Apple is very very tasty",
    "Toroop"
]
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(documents)
```

The output `X` will be a matrix of shape (m x n) where, <br>
m = number of documents
n = number of unique words in the documents

If we were to actually see the `X` matrix(The easier to understand version.):
| `Message`           | `Description`             | `love` | `apple`|`very`|`tasty`|`toroop`|
|---------------------|---------------------------|--------|--------|------|-------|--------| 
| `Message 1`         |  I love apple             | `1`    | `1`    | `0`  | `0`   | `0`    |
| `Message 2`         |  Apple is very very tasty | `0`    | `1`    | `2`  | `1`   | `0`    |
| `Message 3`         |  Toroop                   | `0`    | `0`    | `0`  | `1`   | `1`    |

This actual matrix is:
```
array([[1, 0, 1, 0, 0, 0],
       [1, 1, 0, 1, 0, 2],
       [0, 0, 0, 0, 1, 0]])
```

where the columns are:
```
array(['apple', 'is', 'love', 'tasty', 'toroop', 'very'], dtype=object)
```
The most frequent words like **I** and *punctuations* are ignored for optimization. 

### MultinomialNB
This is the Naive Bayes classifier for multinomial models.
This model is trained using the above obtained count vector and our target.
```
model = MultinomialNB()
model.fit(x_train_count, y_train)
```
Upon calculating the accuracy, the accuracy was calculated to be 
`0.9885139985642498`
