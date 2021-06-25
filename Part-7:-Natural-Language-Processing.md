## What is [Natural Language Processing (NLP)](https://en.wikipedia.org/wiki/Natural_language_processing)?

<img src="https://image.ibb.co/kkaABL/NLP-768x356.png" width="450" height="auto" />

(Source: [Malcom Ridgers et., 2020](https://www.kdnuggets.com/2020/08/natural-language-processing-changing-data-analytics.html))

Natural Language Processing (NLP) is a subfield of [linguistics](https://en.wikipedia.org/wiki/Linguistics), [computer science](https://en.wikipedia.org/wiki/Computer_science), and [artificial intelligence](https://en.wikipedia.org/wiki/Artificial_intelligence) with a specific goal of making a computer capable of "understanding" (processing and analyzing) large amounts of natural language data (e.g. documents and their contextual nuances of language in it), so that information and insights can be accurately extracted which can be categorized and organized. For example, it learn and understand the insights or information in a human speech or text.

### Subtopics & Components

<img src="https://cdn.business2community.com/wp-content/uploads/2021/06/Natural-Language-Generation.jpg" width="400" height="auto" />

(Source: [Mitul Makadia, 2021](https://www.business2community.com/business-intelligence/natural-language-generation-beyond-business-intelligence-02409578))

Some of the common tasks in NLP are,

- [Optical Character Recognition](https://en.wikipedia.org/wiki/Optical_character_recognition): Converts printed/handwritten text from images or documents into machine-encoded text.
- [Speech Recognition](https://en.wikipedia.org/wiki/Speech_recognition): Determines the textual representation of the speech.
- [Speech Synthesis](https://en.wikipedia.org/wiki/Speech_segmentation): Converts text to speech (which is a reverse of Speech Recognition).
- [Word Segmentation (Tokenization)](https://en.wikipedia.org/wiki/Word_segmentation): Separate a chunk of continuous text into separate words (e.g. `my pomeranian dog, that has walked from its 1.5m owner Jason in the city of New York, is brown` becomes `{my pomeranian dog,has walked from,1.5m owner Jason,in the city of New York,is brown}`.
- [Named Entity Recognition](https://en.wikipedia.org/wiki/Named_entity_recognition): Determine from the sentence to tag items/attributes in the text map to proper names such as people or places (e.g. `my pomeranian dog, that has walked from its 1.5m owner Jason in the city of New York, is brown` becomes `dog: {brown - color, pomeranian - breed, action - walking}, owner: {height - 1.5m, name - Jason}, location: {city - New York, country - United States}`).
- [Sentiment Analysis](https://en.wikipedia.org/wiki/Sentiment_analysis): Extracts subjective information from set of documents or text to determine "polarity" about specific objects (e.g. online reviews in social media for marketing).

In general, anything involving parsing or intepreting using linguistics and ML is part of NLP.





### 

1. Fundamental types of english words (for example)
2. Phase structure rules -> rules makes the parse tree -> reveals how the sentence is constructed

3. Speech recognition
   - waveforms -> spectrogram (frequences FFT)
   - vowel sounds and their formant frequency combinations

4. Language model
   - Statistics string of words

Speech synthesis -> Speech recognition in inverse -> Still had robotic sounds



<img src="https://miro.medium.com/max/2048/1*pzjECYWP8WOWhwfCjebZVw.png" width="430" height="auto" />

(Source: [@pramodAIML, 2020](https://medium.com/predict/how-does-nlp-pre-processing-actually-work-8d097c179af1))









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


