## What is [Natural Language Processing (NLP)](https://en.wikipedia.org/wiki/Natural_language_processing)?

<img src="https://miro.medium.com/max/2048/1*pzjECYWP8WOWhwfCjebZVw.png" width="430" height="auto" />

(Source: [@pramodAIML, 2020](https://medium.com/predict/how-does-nlp-pre-processing-actually-work-8d097c179af1))

Natural Language Processing (NLP) is a subfield of linguistics, computer science, and artificial intelligence with a specific goal of making a computer capable of "understanding" (processing and analyzing) large amounts of natural language data (e.g. documents and their contextual nuances of language in it), so that information and insights can be accurately extracted which can be categorized and organized. For example, it make attempt to understand the insights or information in a human speech or text.

To train the model, a pipeline is built to break a complex problem into smaller problems, and making models for each of them and then integrating these models to give a singular output.

This would be an example of an NLP pipeline, for the following sentence received,

> _San Pedro is a town on the southern part of the island of Ambergris Caye in the Belize District of the nation of Belize, in Central America. According to 2015 mid-year estimates, the town has a population of about 16, 444. It is the second-largest town in the Belize District and largest in the Belize Rural South constituency._

1. **Step 1: Sentence Segmentation** - Where it breaks the piece of Breaking the piece of text in various sentences (e.g. splitting from punctuation):
   ```
   1. San Pedro is a town on the southern part of the island of Ambergris Caye in the Belize District of the nation of Belize, in Central America.
   2. According to 2015 mid-year estimates, the town has a population of about 16, 444.
   3. It is the second-largest town in the Belize District and largest in the Belize Rural South constituency.
   ```

2. **Step 2: Word Tokenization** - Where it breaks each sentence into individual words known as a token (e.g. splitting based on space or punctuations): 
   ```
   'San Pedro', 'is', 'a', 'town', ...
   ```

3. **Step 3: Predicting Parts of Speech for each token** - Where it predicts if the word is a noun, verb, adjustive, adverb, pronoun etc. to get a sense what the sentence is talking about. This is achieved by feeding the tokens (and its subsequent words) to a pre-trained part-of-speech classification model so it can classify the sense of the word.
   ```
   
   ```


Predicting whether the word is a noun, verb, adjective, adverb, pronoun, etc. This will help to understand what the sentence is talking about. This can be achieved by feeding the tokens( and the words around it) to a pre-trained part-of-speech classification model. This model was fed a lot of English words with various parts of speech tagged to them so that it classifies the similar words it encounters in future in various parts of speech. Again, the models don’t really understand the ‘sense’ of the words, it just classifies them on the basis of its previous experience. It’s pure statistics.








...

### Basic overview of how it works


