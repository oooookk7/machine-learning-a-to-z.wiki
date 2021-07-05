## What is [Natural Language Processing (NLP)](https://en.wikipedia.org/wiki/Natural_language_processing)?

<img src="https://image.ibb.co/kkaABL/NLP-768x356.png" width="450" height="auto" />

(Source: [Malcom Ridgers et., 2020](https://www.kdnuggets.com/2020/08/natural-language-processing-changing-data-analytics.html))

Natural Language Processing (NLP) is a subfield of [linguistics](https://en.wikipedia.org/wiki/Linguistics), [computer science](https://en.wikipedia.org/wiki/Computer_science), and [artificial intelligence](https://en.wikipedia.org/wiki/Artificial_intelligence) with a specific goal of making a computer capable of "understanding" (processing and analyzing) large amounts of natural language data (e.g. documents) and their contextual nuances of language in it, so that information and insights can be accurately extracted which can be categorized and organized. For example, it can learn and understand the insights or information in a human speech or text.

Some of the common tasks in NLP are,

- [Optical Character Recognition](https://en.wikipedia.org/wiki/Optical_character_recognition): Converts printed/handwritten text from images or documents into machine-encoded text.
- [Speech Recognition](https://en.wikipedia.org/wiki/Speech_recognition): Determines the textual representation of the speech.
- [Speech Synthesis](https://en.wikipedia.org/wiki/Speech_segmentation): Converts text to speech (which is a reverse of Speech Recognition).
- [Word Segmentation (Tokenization)](https://en.wikipedia.org/wiki/Word_segmentation): Separate a chunk of continuous text into separate words.
- [Named Entity Recognition](https://en.wikipedia.org/wiki/Named_entity_recognition): Determine from the sentence to tag items/attributes in the text map to proper names such as people or places.
- [Sentiment Analysis](https://en.wikipedia.org/wiki/Sentiment_analysis): Extracts subjective information from set of documents or text to determine "polarity" about specific objects (e.g. online reviews in social media for marketing).

<img src="https://cdn.business2community.com/wp-content/uploads/2021/06/Natural-Language-Generation.jpg" width="400" height="auto" />

(Source: [Mitul Makadia, 2021](https://www.business2community.com/business-intelligence/natural-language-generation-beyond-business-intelligence-02409578))

In general, anything involving parsing or intepreting using linguistics and ML is part of NLP. It can start from Natural Language Understanding (NLU) to interpret features from the text, it also extents to Natural Language Generation (NLG) to generate a source data into text.

### [Natural Language Understanding (NLU)](https://en.wikipedia.org/wiki/Natural-language_understanding)

Technique where machine reads the given text, comprehends it and interprets a meaning (or information) out of it, like text-processing tasks such as text categorization, analyzing textual content, aggregating new information.

For example (of NER), a given sentence is,
       
> the pomeranian dog, that has walked from its 1.5m owner Jason in the city of New York, is brown

The output becomes categorized as,

```
pet = {animal: dog, brown: color, pomeranian: breed, action: walking}
owner = {height: 1.5m, name: Jason}
location = {city: New York, country: United States}
```

The applications are [Machine translation](https://en.wikipedia.org/wiki/Machine_translation), [Automated reasoning](https://en.wikipedia.org/wiki/Automated_reasoning), [Text categorization](https://en.wikipedia.org/wiki/Text_categorization), [Question answering](https://en.wikipedia.org/wiki/Question_answering), [News gathering](https://medium.com/syncedreview/nlp-in-news-feeds-30f38809914e), [Large-scale content analysis](https://ocean.sagepub.com/blog/no-more-tradeoffs-the-era-of-big-data-content-analysis-has-come), [Voice-activation](https://en.wikipedia.org/wiki/Voice_user_interface).

### [Natural Language Generation (NLG)](https://en.wikipedia.org/wiki/Natural-language_generation)

Converts information from databases or semantic (language/logic) intents (e.g. generated tree to translate languge) into a natural (or readable) language, where it generates content in the form of text and speech based on whatever content is fed into it.

One example is the [The Pollen Forecase for Scotland system](https://www.aclweb.org/anthology/E06-2020/) that reports predicted pollen levels in different parts of Scotland based on given data,

For July 1, 2005, the software produces:
      
> Grass pollen levels for Friday have increased from the moderate to high levels of yesterday with values of around 6 to 7 across most parts of the country. However, in Northern areas, pollen levels will be moderate with values of 4.

In constrant where the actual forecast (written by a human meteorologist) was:

> Pollen counts are expected to remain high at level 6 over most of Scotland, and even level 7 in the south east. The only relief is in the Northern Isles and far northeast of mainland Scotland with medium levels of pollen count.

One of the application is a [Data-to-Text systems](https://linkinghub.elsevier.com/retrieve/pii/S0004370205000998). 

### Piecing together

> For the rest of this notes/study, it only covers the NLU aspect where features are extracted and analysis are applied. 

The documents provided needs to be cleaned and reduced (**Text Preprocessing**), then features are extracted from the corpus (**Feature Extraction**), before analysis comes in.

Some of the key applications in NLP includes,

1. Named Entity Extraction (NER)
2. Syntactical Analysis (Parsing)
3. [Semantic Analysis](https://en.wikipedia.org/wiki/Semantic_analysis_(linguistics))
4. [Sentiment Analysis](https://monkeylearn.com/sentiment-analysis/)
5. [Pragmatic Analysis](https://en.wikipedia.org/wiki/Pragmatics)


## Text Preprocessing

<img src="https://miro.medium.com/max/1400/1*b06OA4v3x3yhQiFNNzbzow.png" width="330" height="auto" />
<img src="https://miro.medium.com/max/2048/1*pzjECYWP8WOWhwfCjebZVw.png" width="470" height="auto" />

(Source: [Harshith, 2019](https://towardsdatascience.com/text-preprocessing-in-natural-language-processing-using-python-6113ff5decd8))
(Source: [@pramodAIML, 2020](https://medium.com/predict/how-does-nlp-pre-processing-actually-work-8d097c179af1))

Text-processing steps are widely used for dimensionality reduction. In the vector space model, each word/term is an axis/dimension, and the text/document/sentence is represented as a vector in the multi-dimensional space, where the number of unique words signifies the number of dimensions.

### Step 1: [Normalization](https://subscription.packtpub.com/book/application_development/9781784391799/2/ch02lvl1sec20/understanding-normalization)

<img src="https://cdn-images-1.medium.com/max/1600/1*e7Y-Rbxky5i2U6awCQILVQ.png" width="350" height="auto" />

(Source: [Kavita Ganesan, 2019](https://www.kdnuggets.com/2019/04/text-preprocessing-nlp-machine-learning.html))

Normalization transforms text into a canonical (standard) form. For example, the words "gooood", "goo-d" and "gud" can be transformed to "good" (or "stopwords", "stop words" to just "stop-words").

This is an important step for noisy texts such as social media comments, text messages, comments or blog posts where abbreviations, misspellings and [out-of-vocabulary words (oov)](https://medium.com/analytics-vidhya/handling-out-of-vocabulary-words-in-natural-language-processing-based-on-context-4bbba16214d5) are prevalent (e.g. [normalization for Tweet were able to improve sentiment classifcation accuracy by ~4%](https://sentic.net/microtext-normalization.pdf)).

### Step 2: [Tokenization](https://blog.floydhub.com/tokenization-nlp)

<img src="https://blog.floydhub.com/content/images/2020/02/tokenization-1.png" width="400" height="auto" />

(Source: [floydhub.com, 2020](https://blog.floydhub.com/tokenization-nlp/))

Before processing a natural language, the algorithm needs to identify the words that constitute a string of characters, hence that's why tokenization is a needed step to proceed with NLP, as the meaning of the text could be easily interpreted by analyzing the words present in the text. It would need to **split the input into smaller chunks** since the model doesn't know anything about the structure of the language before feeding it into the model, and **Represent the input as a vector** to learn the relationship between the words in a sentence or sequence of text.

#### [Tokenizing words](https://www.tensorflow.org/text/guide/tokenizers)

<img src="https://blog.floydhub.com/content/images/2020/02/tokenize.png" width="400" height="auto" />

(Source: [floydhub.com, 2020](https://blog.floydhub.com/tokenization-nlp/))

This is the most simpliest and straightforward approach, where sentences are split into words or terms using spaces or punctuations. 

However using this as a standard approach would run into problems, as you would need a **big vocabulary** when dealing with word tokens you can only learn which are in your training vocabulary, and unknown words are unidentified (the "`<UNK>`" token). You would also run into **combined words** which may cause confusion (e.g. "sunflower" and "flower"). There's also a need to handle **abbreviated words** or new lingos (e.g. "LOL", "TLDR") that may not be identified with a dictionary, and depending on your **type of language**, some doesn't work with spaces (e.g. Chinese).

<img src="https://blog.floydhub.com/content/images/2020/02/chars-tokenization.png" width="400" height="auto" />

(Source: [floydhub.com, 2020](https://blog.floydhub.com/tokenization-nlp/))

Another approach is to split the words character-by-character, and this avoids running into unknown words (and may fit into other types of languages. That however, has it's own major drawbacks.

Characters **lack meaning** unlike words, so there is no guarantee that the learnt result would have any meaning. This also **increases the input computation**, where a 7-word sentence becomes 7-input tokens (e.g. if there are `5` characters in each words, this grows up to `35` tokens), which increases the complexity of the scale of inputs you need to process. This also **limits network choices** as increasing the size of your input sequences at character level also limits the type of network models (e.g. neural networks) you can choose, and may make things more difficult tow work with (e.g. Parts of Speech (POS) tagger/classifier).

#### [Subword Tokenization](https://www.tensorflow.org/text/guide/subwords_tokenizer)

<img src="https://www.thoughtvector.io/blog/subword-tokenization/Subword%20Units.svg" width="300" height="auto" />

(Source: [thoughtvector.io, 2019](https://www.thoughtvector.io/blog/subword-tokenization/))

To resolve the problems raised earlier, we can reuse words and create larger words from smaller ones. For example, words like "any" and "place" which make "anyplace" or compound words like "anyhow" or "anybody". This can also be expanded to split words up like "unfortunately" to "un" + "for" + "tun" + "ate" + "ly" for example. All that is needed is to remember a few words and put them together to create the other words, which requires much less memory and effort.

Depending on the size of the allowed vocabulary set, the larger the vocabulary, the more common words can be tokenize, and the smaller the vocabulary size, the more subword tokens that needs to avoid having to use the "`<UNK>`" token (unidentifable).

The algorithms to achieve them are, [Byte Pair Encoding (BPE)](https://leimao.github.io/blog/Byte-Pair-Encoding), [WordPiece](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/37842.pdf) and [Unigram](https://en.wikipedia.org/wiki/Language_model#Unigram).

### Step 3: Removing [Stop Words](https://medium.com/@saitejaponugoti/stop-words-in-nlp-5b248dadad47)

<img src="https://media.geeksforgeeks.org/wp-content/cdn-uploads/Stop-word-removal-using-NLTK.png" width="400" height="auto" />

(Source: [geeksforgeeks.org, 2021](https://www.geeksforgeeks.org/removing-stop-words-nltk-python/))

Stopwords are words that does not add much meaning to a sentence and can be safely ignored without sacrificing the meaning of the sentence. Some of the most common words are "is", "at", "which", "on" etc. In cases of text classification or sentiment analysis, removing stop words is useful as they do not provide any information to the model.

Some of the **pros** of removing stop words are that stop words occur in abundance, hence it provides little to no unique information for classification/clustering, and hence decreases the dataset and the time to train the model, which potentially improves the performance. The **cons** of such is when such removal can change the meaning of the text (e.g. "This movie is not good" to "movie is good" - if "not" is removed in the pre-processing step), and cause wrong intepretations.

Types of stopwords are,

- [Determiners](https://en.wikipedia.org/wiki/Determiner): Tend to mark nouns where a determiner usually will be followed by a noun (e.g. "the", "a", "an", "another").
- [Coordinating conjunctions](https://www.grammarly.com/blog/coordinating-conjunctions): Connect words, phrases and clauses (e.g. "for", "nor", "but", "or", "yet", "so").
- [Prepositions](https://en.wikipedia.org/wiki/Preposition_and_postposition): Express temporal or spatial relations (e.g. "in", "under", "towards", "before", "after").

The act of removing common phrases that adds not value are called stop phrases, which can be excluded too (e.g. if the phrase "adding to basket" appears frequently in the text with low discriminating power, removing such would be useful).

### Step 4: Stemming and Lemmatization

#### Stemming

<img src="https://res.cloudinary.com/dyd911kmh/image/upload/f_auto,q_auto:best/v1539984207/stemminglemmatization_n8bmou.jpg" width="430" height="auto" />

(Source: [Hafsa Jabeen,2018](https://www.datacamp.com/community/tutorials/stemming-lemmatization-python))

> "In grammar, inflection is the modification of a word to express different grammatical categories such as tense, case, voice, aspect, person, number, gender, and mood. An inflection expresses one or more grammatical categories with a prefix, suffix or infix, or another internal modification such as a vowel change" - [Wikipedia](https://en.wikipedia.org/wiki/Inflection)

Stemming (which meaning is "to remove the stems") is the process that reduces the inflectional forms in words to their root forms such as mapping a group of words to the same stem even if the stem is not a valid word in the language (e.g. chopping off the ends of words).

<img src="https://www.filepicker.io/api/file/LGWKco0Qxib18SlQGaYX" width="400" height="auto" />

(Source: [exploreai.org, n.d.](https://exploreai.org/p/machine-learning-analyzing-text-data))

The three major stemming algorithms that are used are,

- **Porter**: Least aggressive stemming algorithm and one of the commonly used algorithms.
- **Snowball**: An improvement over Porter and has slightly faster computation time than Porter.
- **Lancaster**: Most aggressive stemming algorithm, and unlike Porter and Snowball, it is least intuitive to a reader as the words are hugely reduced, but this is the fastest algorithm amongst the three and helps to reduce the working set of words hugely.

#### Lemmatization

<img src="https://www.baeldung.com/wp-content/uploads/sites/4/2020/06/stemvslemma.png" width="300" height="auto" />
<img src="https://cdn-images-1.medium.com/max/1600/1*z4f7My5peI28lNpZdHk_Iw.png" width="400" height="auto" />

(Source: [Francesco Elia, 2020](https://www.baeldung.com/cs/stemming-vs-lemmatization))
(Source: [Kavita Ganesan, 2019](https://www.kdnuggets.com/2019/04/text-preprocessing-nlp-machine-learning.html))

Lemmatization (which Lemma means the canonical form or dictionary form), unlike Stemming, reduces the inflected words properly to ensure that the root word belongs to the language. Think of a more sophisticated version of stemming where it reduces each word to its base word which can be found in the dictionary.

To do so, it uses the [part-of-speech (POS) tagging](https://en.wikipedia.org/wiki/Part-of-speech_tagging) to achieve it, which below is an example of POS tagging from Dutch to English sentence,

<img src="https://www.researchgate.net/publication/337460636/figure/fig1/AS:828223747284992@1574475337385/Example-of-part-of-speech-POS-tagging-and-lemmatization-for-two-example-sentences-The.ppm" width="600" height="auto" />

(Source: [Klaassen et., 2019](https://www.researchgate.net/publication/337460636_Unpacking_the_Smart_Mobility_Concept_in_the_Dutch_Context_Based_on_a_Text_Mining_Approach))

#### When to use Stemming or Lemmatization?

1. Stemming follows an algorithm with steps to perform on the words which makes it faster, whereas in Lemmatization, it requires to do tagging which (e.g. using [WordNet](https://wordnet.princeton.edu/) corpus) which may make it slower than Stemming.
2. Although both generate the root form of the inflected words, the word stem might not be an actual word whereas lemma is an actual word. The difference is that stem might not be an actual word whereas, lemma is an actual language word, which produces a more accurate result.

## Feature Extraction

<img src="https://res.infoq.com/presentations/nlp-ml-dl/en/slides/sl18-1565253975269.jpg" width="400" height="auto" />

(Source: [Susan Li, 2019](https://www.infoq.com/presentations/nlp-ml-dl/))

After pre-processing the text data, the corpus can be converted to useful features, which serves as inputs for algorithms (e.g. classification of words or prediction of next words).

Depending on the max features requested, the features can be selected based on highest weight/count from the extracted corpus, and can be classified or run into models for further use of the data.


### Syntactical Analysis (Parsing)

Decodes the syntax structure of the given sentence to understand the grammar and relationship between each words. It involves the analysis of words in the sentence for grammar and their arrangement in a manner that shows the relationships among the words.

[For example](https://cloud.google.com/natural-language/docs/analyzing-syntax) is the [Phrase structure rules](https://en.wikipedia.org/wiki/Phrase_structure_rules),
      
<img src="https://www.tutorialspoint.com/natural_language_processing/images/constituency_relation.jpg" width="400" height="auto" />
     
(Source: [tutorialspoint.com, n.d.](https://www.tutorialspoint.com/natural_language_processing/natural_language_processing_syntactic_analysis.htm))

For interpretation,
    
- S: Sentence
- D: Demonstrative
- NP: Noun phrase
- VP: Verb phrase
- AP (optional): Adjective
- PP (optional): Preposition 

They can be broken down into 2 parts, one being the Dependency Trees and the other the Part-of-Speech (POS) tagging.

#### [Dependency Trees](https://phitchuria.wordpress.com/2018/10/11/python-nltk-phrase-structure-parsing-and-dependency-parsing-using-stanford-parser-on-nltk/)

Relationship among the words in a sentence is determined by basic dependency grammar, where it is a class of syntactic text analysis that deals with asymmetrical binary relations between the two lexical words.

For example, for the following sentence,

> Bills on ports and immigration were submitted by Senator Brownback, Republican of Kansas.
         
This results in the following,

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/01/11181146/image-2.png" width="350" height="auto" />

(Source: [SHIVAM BANSAL, 2017](https://www.analyticsvidhya.com/blog/2017/01/ultimate-guide-to-understand-implement-natural-language-processing-codes-in-python/))

Each relation is represented in a form of a triplet:

- **Relation**: The connection or relationship between the dependent (leaf node) and governor (parent node).
- **[Governor](https://en.wikipedia.org/wiki/Government_(linguistics))**: The parent node of the leaf (dependent).
- **[Dependent](https://en.wikipedia.org/wiki/Dependency_grammar)**: The leaf node of the parent (governor).

#### [Part-of-Speech (POS) tagging](https://www.nltk.org/book/ch05.html)

Every word in a sentence is associated with a part of speech tag (nouns, verbs, adjectives, adverbs).
        
For example,
           
<img src="https://cdn-media-1.freecodecamp.org/images/1*f6e0uf5PX17pTceYU4rbCA.jpeg" width="400" height="auto" />

(Source: [Divya Godayal et., 2018](https://www.freecodecamp.org/news/an-introduction-to-part-of-speech-tagging-and-the-hidden-markov-model-953d45338f24/))

These are their advantages,

1. **Word sense disambiguation**: Some languages have multiple meanings according to their usage.

   For example, in sentence 1,
   > Please book my flight

   And in sentence 2,
   > I am going to read a book in the flight

   In sentence 2, "book" is used with a different context, but in POS, sentence 1 is a verb but in sentence 2 it is a noun.

2. **Improving word-based features**: Preseves context using POS which makes stronger features.
   
   For example, in this sentence,

   > book my flight, I will read this book

   Tokens (without POS): 

   ```
   (“book”, 2), (“my”, 1), (“flight”, 1), (“I”, 1), (“will”, 1), (“read”, 1), (“this”, 1)
   ```
                
   Tokens (with POS): 

   ```
   (“book_VB”, 1), (“my_PRP$”, 1), (“flight_NN”, 1), (“I_PRP”, 1), (“will_MD”, 1), (“read_VB”, 1), (“this_DT”, 1), (“book_NN”, 1)
   ```

3. **Normalization and Lemmatization**: Tags are basis of lemmatization process for converting to a word to base form (Lemma).

4. **Efficient Stop word removal**: For example, there are tags that always define the less important words of a language, like,

   ```
   (IN – “within”, “upon”, “except”), (CD – “one”,”two”, “hundred”), (MD – “may”, “mu st”)
   ```

In the case of NLTK library, it uses the tags identified from [Penn tree banking](https://cs.nyu.edu/~grishman/jet/guide/PennPOS.html).

#### Using [Context-Free Grammar (CFG)](https://en.wikipedia.org/wiki/Context-free_grammar)

<img src="https://www.researchgate.net/profile/Yuzhuo-Ren/publication/301880985/figure/fig5/AS:648366987948033@1531594144571/The-parse-trees-of-two-sentences-The-acronyms-in-the-trees-are-S-Sentence-NP-Noun.png" width="500" height="auto" />

(Source: [Yuzhuo Ren et., 2016](https://www.researchgate.net/publication/301880985_Measuring_and_Predicting_Tag_Importance_for_Image_Retrieval))

Applying the CFG rules, it produces the above CFG tree based on a sentence like (e.g. "the dog saw a man in the park") where,

<img src="https://www.nltk.org/images/srparser1-6.png" width="600" height="auto" />

(Source: [nltk.org, n.d.](https://www.nltk.org/book/ch08.html))

To read more and understand CFG, read [here](https://www.tutorialspoint.com/automata_theory/context_free_grammar_introduction.htm).

### Entity Extraction

Entities are defined as important chunks of a sentence, such a noun phrase or a verb phrase.

Other examples not covered here is,

- [Latent Dirichlet Allocation (LDA)](https://towardsdatascience.com/latent-dirichlet-allocation-lda-9d1cd064ffa2) algorithm: Used for [Topic Modeling](https://www.analyticsvidhya.com/blog/2016/08/beginners-guide-to-topic-modeling-in-python/) where it identifies the topics present in text corpus (e.g. "health", "doctor", "patient", "hospital")

Examples will be covered in Text Vectorization section,

- N-Grams (Bag-of-Words): Identifying the common words.
- TF-IDF: Extraction using statistical features.
- Word Embedding: Identify similarity between words.

#### [Named Entity Extraction (NER)](https://en.wikipedia.org/wiki/Named-entity_recognition)

Identifies semantic relationships between 2 or more entities in a text which can be names, places, organizations.

There are 2 [types of extraction](https://cloud.google.com/natural-language/docs/analyzing-entities),

1. Entity type: Person, place, organization etc.
2. Salience: Importance or centrality of an entity on the scale of `0`-`1`.

## Text Vectorization

<img src="https://gdcoder.com/content/images/2019/06/Screen-Shot-2019-06-14-at-00.13.04.png" width="350" height="auto" />

(Source: [GEORGIOS DRAKOS, 2019](https://gdcoder.com/nlp-transforming-tokens-into-features-tf-idf/))

This technique turns text into vectors (or arrays for example) that can be fed to ML models as features. To do so, it utilises the One Hot Encoding, where for each feature is mapped to a new "column" and if the word/character/phrase exists in the sentence, it is set to `1` (else `0`).

For example,

| Document ID | Contents |
| -- | -- |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_1" /> | "The sky is blue." |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_2" /> | "The sun is bright today." |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_3" /> | "The sun in the sky is bright." |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_4" /> | "We can see the shining sun, the bright sun."  |

After the removal of stop words, it becomes,

| Document ID | Contents |
| -- | -- |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_1" /> | "sky blue" |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_2" /> | "sun bright today" |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_3" /> | "sun sky bright" |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_4" /> | "can see shining sun bright sun"  |

Text vectorization would represent it as a One-Hot Encoding like,

| Document ID | "sky" | "blue" | "sun" | "bright" | "today" | "can" | "see" | "shining" |
| -- | -- | -- | -- | -- | -- | -- | -- | -- |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_1" /> | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_2" /> | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_3" /> | 1 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_4" /> | 0 | 0 | 1 | 1 | 0 | 1 | 1 | 1 |

### [Bag of Words (BoW)](https://en.wikipedia.org/wiki/Bag-of-words_model)

<img src="https://www.researchgate.net/profile/Mahidhar-Dwarampudi/publication/332750897/figure/fig1/AS:753228996149248@1556595195566/Bag-of-Words-representation-of-the-sentence-It-is-the-best-of-the-best-where-every.ppm" width="400" height="auto" />

(Source: [Mahidhar Dwarampudi, 2019](https://www.researchgate.net/publication/332750897_Twitter_Sentiment_Analysis_using_Distributed_Word_and_Sentence_Representation))

Expanding from the default idea of text vectorization, it displays the word/character/phrase frequencies (aka known as count vectorizer). Imagine a bag full of words, and you picking the word one by one and counting their frequencies. The **cons** are the ignored order of word/character/phrase (e.g. "No, I have money" becomes `{"I": 1, "have": 1, "No": 1, "money": 1}`) which removes context or meaning. It tends to be very high dimensional, where in cases if the corpus accounts only 90% of the most common English words that occurs only once, which according to the Oxford dictionary English Corpus, it may result in a vector of at least 7000 dimensions where most of them are zeros (sparse matrix). Regardless, it is simple and can bring quick results for simple problems.

For example, it becomes,

| Document ID | "sky" | "blue" | "sun" | "bright" | "today" | "can" | "see" | "shining" |
| -- | -- | -- | -- | -- | -- | -- | -- | -- |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_1" /> | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_2" /> | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_3" /> | 1 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d_4" /> | 0 | 0 | 2 | 1 | 0 | 1 | 1 | 1 |


#### [n-gram](https://en.wikipedia.org/wiki/N-gram)

<img src="https://d33wubrfki0l68.cloudfront.net/d851cde48c4f2b7be4c1433aa1a5538cb77e2aee/232ee/images/introduction-n-gram-language-models_files/ngram-language-model-explained-with-examples.png" width="400" height="auto" />
<img src="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSYLdL83RmYtb0GH9y2gedrwGVSS-RCRgrf0A2Dm1uKekQV2wCNZ3PFqbQGOrdeqpC6oyo&usqp=CAU" width="500" height="auto" />

(Source: [Tobias Sterbak, 2019](https://www.depends-on-the-definition.com/introduction-n-gram-language-models/))
(Source: [Dan Jurafsky, 2018](https://www.cs.brandeis.edu/~cs136a/CS136a_Slides/CS136a_Lect11_PerplexityAndSmoothing.pdf))

Again expanding from the default BoW model (which is unigram), it allows for `n`-gram types of features isntead. 

For example, 

> "This is a great song"

For `2`-gram it becomes,

> "This is", "is a", "a great", "great song"

For `3`-gram it becomes, 

> `"This is a", "a great song"`. 

Examples of such usage is DNA sequencing (e.g. AG, GC, CT, TT, TC, CG, GA).

To obtain the [probability of a sentence sequence](https://web.stanford.edu/~jurafsky/slp3/slides/LM_4.pdf), the **mathematical description** of the probability can be presented as such,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P[w_1 \times w_2 \times ... \times w_n] = \prod_{i} P[w_i | w_1 \times w_2 \times ... \times w_{i-1}]" /><br>

Which for the example sentence `"its water is so transparent"`, it becomes,

> P["its water is so transparent"] = P["its"] × P["water" | "its"] × P["is" | "its water"] × ...

### [Term Frequency-Inverse Document Frequency (TF-IDF)](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)

It is a statistical technique that quantifies the importance of a word/phase/character in a sentence/document based on how often in appears in that sentence/document given a collection of sentences/documents (corpus). The intuition is for example - if a word occurs too frequently in a sentence, it should be more important and relevant than other words (and it ought to have a higher score (TF)), but if a word appears too many times many sentences (or paragraphs), it's proabbly not a meaningful word and hence would be allocated to a lower score (IDF).

For example, after the removal of stop words,

**Step 1: Compute TF, to find document-word matrix and then normalize the rows to sum to `1`**,

<img src="https://sci2lab.github.io/ml_tutorial/images/tfidf_ex1.png" width="600" height="auto" />

(Source: [sci2lab, n.d.](https://sci2lab.github.io/ml_tutorial/tfidf/))

**Step 2: Compute IDF, to find the number of documents in which each word occurs, then compute the formula**,

<img src="https://sci2lab.github.io/ml_tutorial/images/tfidf_ex2.png" width="600" height="auto" />

(Source: [sci2lab, n.d.](https://sci2lab.github.io/ml_tutorial/tfidf/))

**Step 3: Compute the TF-IDF by multiplying the TF and IDF scores**,

<img src="https://sci2lab.github.io/ml_tutorial/images/tfidf_ex3.png" width="600" height="auto" />

(Source: [sci2lab, n.d.](https://sci2lab.github.io/ml_tutorial/tfidf/))


### [Word Embedding](https://jalammar.github.io/illustrated-word2vec/)

Represents words as vector and redefines the high dimensional word features into low dimensional vectors by preserving contextual similarity in the corpus. It is used in [Convolutional Neural Networks (CNN)](https://en.wikipedia.org/wiki/Convolutional_neural_network) and [Recurrent Neural Networks](https://en.wikipedia.org/wiki/Recurrent_neural_network).

Examples are [Word2Vec](https://www.tensorflow.org/tutorials/text/word2vec) and [GloVe](https://nlp.stanford.edu/projects/glove/).

For an intuition, take for example an personality traits with its range, 

<img src="https://jalammar.github.io/images/word2vec/big-five-personality-traits-score.png" width="300" height="auto" />

(Source: [Jay Alammar, 2019](https://jalammar.github.io/illustrated-word2vec/))

Then for example person Jay, his personality traits can be plotted like this,

<img src="https://jalammar.github.io/images/word2vec/personality-two-persons.png" width="400" height="auto" />

(Source: [Jay Alammar, 2019](https://jalammar.github.io/illustrated-word2vec/))

Suppose we want to find a person similar to Jay, we can compare via the matrix,

<img src="https://jalammar.github.io/images/word2vec/embeddings-cosine-personality.png" width="400" height="auto"/>

(Source: [Jay Alammar, 2019](https://jalammar.github.io/illustrated-word2vec/))

The similarity score using the [Cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity) tells us that Person 1 is the most similar.

So how does this works in words or corpus? Take for example words such as queen, king, man, woman, in a color-coded representation,

<img src="https://jalammar.github.io/images/word2vec/king-colored-embedding.png" width="600" height="auto" /><br>

<img src="https://jalammar.github.io/images/word2vec/king-man-woman-embedding.png" width="500" height="auto" /><br>

<img src="https://jalammar.github.io/images/word2vec/king-analogy-viz.png" width="500" height="auto"/>

(Source: [Jay Alammar, 2019](https://jalammar.github.io/illustrated-word2vec/))

Then to derive "queen", we do the following,

```
queen = king - man + woman
```

This is intuitive since a king that isn't a man but a women should relate closely to a queen.


## Analysis

These are the types of key components and analysis carried out.

Ones that have been covered before are:

- Named Entity Extraction (NER)
- Syntactical Analysis (Parsing)

### [Semantic Analysis](https://en.wikipedia.org/wiki/Semantic_analysis_(linguistics))

"Semantic" means "related to meaning or logic". It seeks to understand natural language-the way humans communicate based on meaning and context, and get a sense of the implied meaning. It processes the logical structure of the sentences to identify the most relevant elements in the text and understand the topic discussed.

[For example](https://cloud.google.com/natural-language/docs/classifying-text), it understands that a tweet is talking about politics/economics even if it doesn't contain the actual words but contains related conceptual words (e.g. election, Democrat, speaker of the house, budget, tax, inflation).

### [Sentiment Analysis](https://monkeylearn.com/sentiment-analysis/)

Detects polarity (e.g. positive or negative opinion) in given sentences and try to understand the sentiment behind every sentence.

[Relies on factors](https://cloud.google.com/natural-language/docs/analyzing-sentiment),

1. Polarity: Object with value from `-1` to `+1` to rate the sentiments of given sentence as negative or positive.
2. Magnitude: Value of magnitude ranges from `0` to `∞` to signify the weight of assigned polarity.

In a nutshell, focuses on polarity (e.g. positive/negative/neutral) but also the feelings and emotions (e.g. angry/happy/sad) and intentions (e.g. interested/uninterested).

### [Pragmatic Analysis](https://en.wikipedia.org/wiki/Pragmatics)

Most complex part of the NLP analysis process, as it deals with outside word knowledge (e.g. external information apart from the existing documents/queries). It focuses re-interprets what was described to understand the actual context of the contents or meaning, and is intended to analyze statements in relation to preceding or succeeding statements (or even overall paragraph) to understand its meaning/context.

[For example](https://www.oreilly.com/library/view/python-natural-language/9781787121423/03d0bf64-f5c3-474a-904e-a4781b02606e.xhtml), in this sentence,

> I designed the flower today. But didn’t have the right colors

The commoun noun is "flowers" but the model decodes to what the person is trying to say as "not having the right colors", which requires the computer to look for the earlier statement to get the context right in the sentence.

In summary, it is attempting to find the actual meaning or context rather than the words in the sentence alone (e.g. "What time is it?" could be a question, or a sarcastic reprimanding of a teacher to a student for being late).