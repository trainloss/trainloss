/**
 * The research behind each built-in model: the paper that introduced it and the earlier
 * work its design rests on. Each entry carries enough to identify the paper (authors,
 * venue and an identifier) and a short account of what it contributed. Papers with an
 * open copy (arXiv, or one listed under `pdf`) open in TrainLoss's PDF viewer; the copies
 * are downloaded when first opened, never shipped with the app.
 */

export interface Paper {
  id: string;
  title: string;
  /** As the paper lists them, shortened with "et al." after the first few. */
  authors: string;
  year: number;
  /** Journal, conference or publisher. */
  venue: string;
  /** arXiv number, DOI or report number, when the paper has one. */
  identifier: string | null;
  /** What the paper contributed, in a sentence or two. */
  contribution: string;
  /**
   * An open copy of the paper that is not on arXiv: the publisher's open archive or the
   * authors' own copy. Papers on arXiv are read from there.
   */
  pdf?: string;
}

export interface ModelPapers {
  /** Papers that introduced the model itself. */
  introduced: Paper[];
  /** Earlier work the model's design or training rests on, oldest first. */
  foundations: Paper[];
}

const PAPER_LIST: readonly Paper[] = [
  {
    id: 'mcculloch-pitts-1943',
    title: 'A Logical Calculus of the Ideas Immanent in Nervous Activity',
    authors: 'W. S. McCulloch, W. Pitts',
    year: 1943,
    venue: 'Bulletin of Mathematical Biophysics 5',
    identifier: 'doi:10.1007/BF02478259',
    contribution:
      'Modeled a neuron as a threshold unit that fires when the weighted sum of its inputs passes a threshold, and showed that networks of such units can compute logical functions.',
  },
  {
    id: 'hebb-1949',
    title: 'The Organization of Behavior: A Neuropsychological Theory',
    authors: 'D. O. Hebb',
    year: 1949,
    venue: 'Wiley (book)',
    identifier: null,
    contribution:
      'Proposed that a connection between two neurons strengthens when they are active together, the first rule for how a network of units could learn.',
  },
  {
    id: 'rosenblatt-1958',
    title:
      'The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain',
    authors: 'F. Rosenblatt',
    year: 1958,
    venue: 'Psychological Review 65(6)',
    identifier: 'doi:10.1037/h0042519',
    contribution:
      'Introduced the perceptron: sensory units feed randomly connected association units, and response units learn weights on those associations from examples with an error-correcting rule.',
  },
  {
    id: 'hay-1960',
    title: 'Mark I Perceptron Operators’ Manual',
    authors: 'J. C. Hay, B. E. Lynch, D. R. Smith',
    year: 1960,
    venue: 'Cornell Aeronautical Laboratory, Report VG-1196-G-5',
    identifier: 'DTIC AD0236965',
    contribution:
      'Describes the machine built from Rosenblatt’s design: a 20 × 20 photocell camera, 512 association units wired on a plugboard and 8 response units whose weights were motor-driven potentiometers.',
  },
  {
    id: 'hubel-wiesel-1962',
    title:
      'Receptive Fields, Binocular Interaction and Functional Architecture in the Cat’s Visual Cortex',
    authors: 'D. H. Hubel, T. N. Wiesel',
    year: 1962,
    venue: 'Journal of Physiology 160(1)',
    identifier: 'doi:10.1113/jphysiol.1962.sp006837',
    contribution:
      'Found simple cells that respond to edges at one place and orientation, and complex cells that respond to the same edge over a wider area, the pattern convolution and pooling layers copy.',
  },
  {
    id: 'minsky-papert-1969',
    title: 'Perceptrons: An Introduction to Computational Geometry',
    authors: 'M. Minsky, S. Papert',
    year: 1969,
    venue: 'MIT Press (book)',
    identifier: null,
    contribution:
      'Proved that a single trained layer cannot compute some simple functions, such as parity, which made learning the weights of hidden layers the problem to solve.',
  },
  {
    id: 'fukushima-1980',
    title:
      'Neocognitron: A Self-Organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position',
    authors: 'K. Fukushima',
    year: 1980,
    venue: 'Biological Cybernetics 36(4)',
    identifier: 'doi:10.1007/BF00344251',
    contribution:
      'Stacked layers of feature detectors that share weights across positions with layers that tolerate small shifts, the layout later convolutional networks follow. Its weights were not learned by backpropagation.',
  },
  {
    id: 'rumelhart-1986',
    title: 'Learning Representations by Back-Propagating Errors',
    authors: 'D. E. Rumelhart, G. E. Hinton, R. J. Williams',
    year: 1986,
    venue: 'Nature 323',
    identifier: 'doi:10.1038/323533a0',
    contribution:
      'Showed that backpropagation, passing the error gradient backward through each layer, trains hidden units to learn useful internal features.',
  },
  {
    id: 'sejnowski-1987',
    title: 'Parallel Networks that Learn to Pronounce English Text',
    authors: 'T. J. Sejnowski, C. R. Rosenberg',
    year: 1987,
    venue: 'Complex Systems 1(1)',
    identifier: null,
    contribution:
      'Introduced NETtalk, a network with one hidden layer trained by backpropagation to map a window of seven letters to the phoneme of the middle letter.',
    pdf: 'https://content.wolfram.com/sites/13/2018/02/01-1-10.pdf',
  },
  {
    id: 'lecun-1989',
    title: 'Backpropagation Applied to Handwritten Zip Code Recognition',
    authors:
      'Y. LeCun, B. Boser, J. S. Denker, D. Henderson, R. E. Howard, W. Hubbard, L. D. Jackel',
    year: 1989,
    venue: 'Neural Computation 1(4)',
    identifier: 'doi:10.1162/neco.1989.1.4.541',
    contribution:
      'Trained a network with shared-weight convolution layers end to end by backpropagation, so the feature detectors were learned from the zip code digits instead of designed by hand.',
    pdf: 'http://yann.lecun.com/exdb/publis/pdf/lecun-89e.pdf',
  },
  {
    id: 'lecun-1990',
    title: 'Handwritten Digit Recognition with a Back-Propagation Network',
    authors:
      'Y. LeCun, B. Boser, J. S. Denker, D. Henderson, R. E. Howard, W. Hubbard, L. D. Jackel',
    year: 1990,
    venue: 'Advances in Neural Information Processing Systems 2',
    identifier: null,
    contribution:
      'Added subsampling layers between the convolutions, alternating feature extraction with averaging that lowers resolution, the pattern LeNet-5 keeps.',
    pdf: 'https://proceedings.neurips.cc/paper_files/paper/1989/file/53c3bce66e43be4f209556518c2fcb54-Paper.pdf',
  },
  {
    id: 'hochreiter-1997',
    title: 'Long Short-Term Memory',
    authors: 'S. Hochreiter, J. Schmidhuber',
    year: 1997,
    venue: 'Neural Computation 9(8)',
    identifier: 'doi:10.1162/neco.1997.9.8.1735',
    contribution:
      'Introduced the LSTM cell, whose gated memory carries information across many time steps without the gradient vanishing.',
    pdf: 'http://www.bioinf.jku.at/publications/older/2604.pdf',
  },
  {
    id: 'lecun-1998',
    title: 'Gradient-Based Learning Applied to Document Recognition',
    authors: 'Y. LeCun, L. Bottou, Y. Bengio, P. Haffner',
    year: 1998,
    venue: 'Proceedings of the IEEE 86(11)',
    identifier: 'doi:10.1109/5.726791',
    contribution:
      'Introduced LeNet-5 and the MNIST digits, and showed whole document recognizers trained with gradients.',
    pdf: 'http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf',
  },
  {
    id: 'deng-2009',
    title: 'ImageNet: A Large-Scale Hierarchical Image Database',
    authors: 'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei',
    year: 2009,
    venue: 'CVPR 2009',
    identifier: 'doi:10.1109/CVPR.2009.5206848',
    contribution:
      'Built ImageNet, millions of labeled photos, which gave deep networks enough data to train on.',
    pdf: 'https://www.image-net.org/static_files/papers/imagenet_cvpr09.pdf',
  },
  {
    id: 'nair-2010',
    title: 'Rectified Linear Units Improve Restricted Boltzmann Machines',
    authors: 'V. Nair, G. E. Hinton',
    year: 2010,
    venue: 'ICML 2010',
    identifier: null,
    contribution:
      'Used rectified linear units, max(0, x), which train faster than saturating units such as tanh.',
    pdf: 'https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf',
  },
  {
    id: 'ciresan-2011',
    title: 'Flexible, High Performance Convolutional Neural Networks for Image Classification',
    authors: 'D. C. Cireşan, U. Meier, J. Masci, L. M. Gambardella, J. Schmidhuber',
    year: 2011,
    venue: 'IJCAI 2011',
    identifier: null,
    contribution:
      'Trained deep convolutional networks on GPUs, making networks of that size practical to train.',
    pdf: 'https://www.ijcai.org/Proceedings/11/Papers/210.pdf',
  },
  {
    id: 'hinton-2012',
    title: 'Improving Neural Networks by Preventing Co-adaptation of Feature Detectors',
    authors: 'G. E. Hinton, N. Srivastava, A. Krizhevsky, I. Sutskever, R. R. Salakhutdinov',
    year: 2012,
    venue: 'arXiv',
    identifier: 'arXiv:1207.0580',
    contribution:
      'Introduced dropout: switching off a random half of the units for each training example, which reduces overfitting.',
  },
  {
    id: 'krizhevsky-2012',
    title: 'ImageNet Classification with Deep Convolutional Neural Networks',
    authors: 'A. Krizhevsky, I. Sutskever, G. E. Hinton',
    year: 2012,
    venue: 'Advances in Neural Information Processing Systems 25',
    identifier: null,
    contribution:
      'Introduced AlexNet, which won ILSVRC-2012 with a deep convolutional network trained on two GPUs using ReLU, dropout and data augmentation.',
    pdf: 'https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf',
  },
  {
    id: 'graves-2013',
    title: 'Generating Sequences With Recurrent Neural Networks',
    authors: 'A. Graves',
    year: 2013,
    venue: 'arXiv',
    identifier: 'arXiv:1308.0850',
    contribution:
      'Showed that deep LSTM networks can generate text and handwriting one step at a time.',
  },
  {
    id: 'kalchbrenner-2013',
    title: 'Recurrent Continuous Translation Models',
    authors: 'N. Kalchbrenner, P. Blunsom',
    year: 2013,
    venue: 'EMNLP 2013',
    identifier: null,
    contribution:
      'Translated by encoding a whole source sentence into a vector and decoding the target sentence from it.',
    pdf: 'https://aclanthology.org/D13-1176.pdf',
  },
  {
    id: 'zeiler-2014',
    title: 'Visualizing and Understanding Convolutional Networks',
    authors: 'M. D. Zeiler, R. Fergus',
    year: 2014,
    venue: 'ECCV 2014',
    identifier: 'arXiv:1311.2901',
    contribution:
      'Visualized what each layer of a convolutional network responds to, and improved on AlexNet with smaller first-layer filters and stride.',
  },
  {
    id: 'sermanet-2014',
    title:
      'OverFeat: Integrated Recognition, Localization and Detection using Convolutional Networks',
    authors: 'P. Sermanet, D. Eigen, X. Zhang, M. Mathieu, R. Fergus, Y. LeCun',
    year: 2014,
    venue: 'ICLR 2014',
    identifier: 'arXiv:1312.6229',
    contribution:
      'Applied one convolutional network densely across an image for classification, localization and detection.',
  },
  {
    id: 'cho-2014',
    title:
      'Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation',
    authors:
      'K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk, Y. Bengio',
    year: 2014,
    venue: 'EMNLP 2014',
    identifier: 'arXiv:1406.1078',
    contribution:
      'Introduced the RNN encoder–decoder for translation and the gated recurrent unit (GRU).',
  },
  {
    id: 'sutskever-2014',
    title: 'Sequence to Sequence Learning with Neural Networks',
    authors: 'I. Sutskever, O. Vinyals, Q. V. Le',
    year: 2014,
    venue: 'Advances in Neural Information Processing Systems 27',
    identifier: 'arXiv:1409.3215',
    contribution:
      'Translated English to French with a 4-layer LSTM encoder and decoder, and found that reversing the source sentence makes training easier.',
  },
  {
    id: 'bahdanau-2014',
    title: 'Neural Machine Translation by Jointly Learning to Align and Translate',
    authors: 'D. Bahdanau, K. Cho, Y. Bengio',
    year: 2014,
    venue: 'ICLR 2015',
    identifier: 'arXiv:1409.0473',
    contribution:
      'Introduced attention: at each output word the decoder takes a weighted average of all encoder states instead of relying on one fixed vector.',
  },
  {
    id: 'szegedy-2014',
    title: 'Going Deeper with Convolutions',
    authors: 'C. Szegedy, W. Liu, Y. Jia, P. Sermanet, S. Reed, D. Anguelov, et al.',
    year: 2014,
    venue: 'CVPR 2015',
    identifier: 'arXiv:1409.4842',
    contribution:
      'Introduced GoogLeNet, which uses 1 × 1 convolutions to reduce the channels before expensive convolutions, the idea behind bottleneck blocks.',
  },
  {
    id: 'simonyan-2014',
    title: 'Very Deep Convolutional Networks for Large-Scale Image Recognition',
    authors: 'K. Simonyan, A. Zisserman',
    year: 2014,
    venue: 'ICLR 2015',
    identifier: 'arXiv:1409.1556',
    contribution:
      'Introduced the VGG networks: stacks of 3 × 3 convolutions only, showing that depth improves accuracy.',
  },
  {
    id: 'he-2015-delving',
    title:
      'Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification',
    authors: 'K. He, X. Zhang, S. Ren, J. Sun',
    year: 2015,
    venue: 'ICCV 2015',
    identifier: 'arXiv:1502.01852',
    contribution:
      'Derived the weight initialization for ReLU networks that keeps signals from shrinking or growing with depth.',
  },
  {
    id: 'ioffe-2015',
    title:
      'Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift',
    authors: 'S. Ioffe, C. Szegedy',
    year: 2015,
    venue: 'ICML 2015',
    identifier: 'arXiv:1502.03167',
    contribution:
      'Normalized each channel over the batch during training, which allows much deeper networks and higher learning rates.',
  },
  {
    id: 'srivastava-2015',
    title: 'Highway Networks',
    authors: 'R. K. Srivastava, K. Greff, J. Schmidhuber',
    year: 2015,
    venue: 'arXiv',
    identifier: 'arXiv:1505.00387',
    contribution:
      'Added gated shortcuts that let information skip layers, making networks with many layers trainable.',
  },
  {
    id: 'dai-2015',
    title: 'Semi-supervised Sequence Learning',
    authors: 'A. M. Dai, Q. V. Le',
    year: 2015,
    venue: 'Advances in Neural Information Processing Systems 28',
    identifier: 'arXiv:1511.01432',
    contribution:
      'Pretrained a recurrent network as a language model on unlabeled text and then fine-tuned it for classification.',
  },
  {
    id: 'zhu-2015',
    title:
      'Aligning Books and Movies: Towards Story-like Visual Explanations by Watching Movies and Reading Books',
    authors: 'Y. Zhu, R. Kiros, R. Zemel, R. Salakhutdinov, R. Urtasun, A. Torralba, S. Fidler',
    year: 2015,
    venue: 'ICCV 2015',
    identifier: 'arXiv:1506.06724',
    contribution: 'Collected BookCorpus, the unpublished books GPT-1 and BERT were trained on.',
  },
  {
    id: 'he-2015',
    title: 'Deep Residual Learning for Image Recognition',
    authors: 'K. He, X. Zhang, S. Ren, J. Sun',
    year: 2015,
    venue: 'CVPR 2016',
    identifier: 'arXiv:1512.03385',
    contribution:
      'Introduced residual networks: each block learns a change that is added to its input through a shortcut, which made networks of 50 to 152 layers train well.',
  },
  {
    id: 'sennrich-2016',
    title: 'Neural Machine Translation of Rare Words with Subword Units',
    authors: 'R. Sennrich, B. Haddow, A. Birch',
    year: 2016,
    venue: 'ACL 2016',
    identifier: 'arXiv:1508.07909',
    contribution:
      'Split words into subword units with byte-pair encoding, so a fixed vocabulary covers rare and unseen words.',
  },
  {
    id: 'he-2016-identity',
    title: 'Identity Mappings in Deep Residual Networks',
    authors: 'K. He, X. Zhang, S. Ren, J. Sun',
    year: 2016,
    venue: 'ECCV 2016',
    identifier: 'arXiv:1603.05027',
    contribution:
      'Moved normalization and activation in front of each residual branch, leaving the shortcut a clean identity path. Pre-norm transformers follow the same idea.',
  },
  {
    id: 'hendrycks-2016',
    title: 'Gaussian Error Linear Units (GELUs)',
    authors: 'D. Hendrycks, K. Gimpel',
    year: 2016,
    venue: 'arXiv',
    identifier: 'arXiv:1606.08415',
    contribution:
      'Introduced GELU, an activation that weights each input by the chance a standard normal value is below it.',
  },
  {
    id: 'ba-2016',
    title: 'Layer Normalization',
    authors: 'J. L. Ba, J. R. Kiros, G. E. Hinton',
    year: 2016,
    venue: 'arXiv',
    identifier: 'arXiv:1607.06450',
    contribution:
      'Normalized across the features of each example instead of across the batch, which works for sequences and batch sizes of one.',
  },
  {
    id: 'wu-2016',
    title:
      'Google’s Neural Machine Translation System: Bridging the Gap between Human and Machine Translation',
    authors: 'Y. Wu, M. Schuster, Z. Chen, Q. V. Le, M. Norouzi, et al.',
    year: 2016,
    venue: 'arXiv',
    identifier: 'arXiv:1609.08144',
    contribution: 'Described the WordPiece subword vocabulary that BERT uses.',
  },
  {
    id: 'press-2017',
    title: 'Using the Output Embedding to Improve Language Models',
    authors: 'O. Press, L. Wolf',
    year: 2017,
    venue: 'EACL 2017',
    identifier: 'arXiv:1608.05859',
    contribution:
      'Tied the input embedding and the output layer to one matrix, which saves parameters and improves language models.',
  },
  {
    id: 'vaswani-2017',
    title: 'Attention Is All You Need',
    authors:
      'A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin',
    year: 2017,
    venue: 'Advances in Neural Information Processing Systems 30',
    identifier: 'arXiv:1706.03762',
    contribution:
      'Introduced the Transformer, which replaces recurrence with multi-head self-attention and feed-forward layers, so every position is processed in parallel.',
  },
  {
    id: 'liu-2018',
    title: 'Generating Wikipedia by Summarizing Long Sequences',
    authors: 'P. J. Liu, M. Saleh, E. Pot, B. Goodrich, R. Sepassi, Ł. Kaiser, N. Shazeer',
    year: 2018,
    venue: 'ICLR 2018',
    identifier: 'arXiv:1801.10198',
    contribution:
      'Used only the decoder of the Transformer as a language model, the layout of the GPT models.',
  },
  {
    id: 'howard-2018',
    title: 'Universal Language Model Fine-tuning for Text Classification',
    authors: 'J. Howard, S. Ruder',
    year: 2018,
    venue: 'ACL 2018',
    identifier: 'arXiv:1801.06146',
    contribution:
      'Showed that a language model pretrained on general text can be fine-tuned for many classification tasks.',
  },
  {
    id: 'peters-2018',
    title: 'Deep Contextualized Word Representations',
    authors: 'M. E. Peters, M. Neumann, M. Iyyer, M. Gardner, C. Clark, K. Lee, L. Zettlemoyer',
    year: 2018,
    venue: 'NAACL 2018',
    identifier: 'arXiv:1802.05365',
    contribution:
      'Introduced ELMo, word vectors taken from a pretrained bidirectional language model that change with context.',
  },
  {
    id: 'radford-2018',
    title: 'Improving Language Understanding by Generative Pre-Training',
    authors: 'A. Radford, K. Narasimhan, T. Salimans, I. Sutskever',
    year: 2018,
    venue: 'OpenAI technical report',
    identifier: null,
    contribution:
      'Introduced GPT-1: a 12-layer Transformer decoder pretrained as a language model on books and then fine-tuned for each task.',
    pdf: 'https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf',
  },
  {
    id: 'devlin-2018',
    title: 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding',
    authors: 'J. Devlin, M.-W. Chang, K. Lee, K. Toutanova',
    year: 2018,
    venue: 'NAACL 2019',
    identifier: 'arXiv:1810.04805',
    contribution:
      'Introduced BERT: a Transformer encoder pretrained by predicting masked words from both sides and whether two sentences follow each other.',
  },
  {
    id: 'radford-2019',
    title: 'Language Models are Unsupervised Multitask Learners',
    authors: 'A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, I. Sutskever',
    year: 2019,
    venue: 'OpenAI technical report',
    identifier: null,
    contribution:
      'Introduced GPT-2: a larger decoder with normalization moved before each sublayer, trained on WebText, that performs tasks it was never fine-tuned for.',
    pdf: 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf',
  },
  {
    id: 'child-2019',
    title: 'Generating Long Sequences with Sparse Transformers',
    authors: 'R. Child, S. Gray, A. Radford, I. Sutskever',
    year: 2019,
    venue: 'arXiv',
    identifier: 'arXiv:1904.10509',
    contribution:
      'Limited some attention layers to nearby or strided positions, so attention costs less on long sequences.',
  },
  {
    id: 'shazeer-2019',
    title: 'Fast Transformer Decoding: One Write-Head is All You Need',
    authors: 'N. Shazeer',
    year: 2019,
    venue: 'arXiv',
    identifier: 'arXiv:1911.02150',
    contribution:
      'Introduced multi-query attention: all heads share one key and value head, which makes decoding faster.',
  },
  {
    id: 'zhang-2019',
    title: 'Root Mean Square Layer Normalization',
    authors: 'B. Zhang, R. Sennrich',
    year: 2019,
    venue: 'Advances in Neural Information Processing Systems 32',
    identifier: 'arXiv:1910.07467',
    contribution:
      'Introduced RMSNorm, which scales by the root mean square without subtracting the mean, so it costs less than layer norm.',
  },
  {
    id: 'shazeer-2020',
    title: 'GLU Variants Improve Transformer',
    authors: 'N. Shazeer',
    year: 2020,
    venue: 'arXiv',
    identifier: 'arXiv:2002.05202',
    contribution:
      'Replaced the feed-forward layer with gated linear units such as SwiGLU, where one projection gates another.',
  },
  {
    id: 'brown-2020',
    title: 'Language Models are Few-Shot Learners',
    authors: 'T. B. Brown, B. Mann, N. Ryder, M. Subbiah, J. Kaplan, et al.',
    year: 2020,
    venue: 'Advances in Neural Information Processing Systems 33',
    identifier: 'arXiv:2005.14165',
    contribution:
      'Introduced GPT-3 and its family of sizes from 125M to 175B parameters, and showed tasks learned from examples in the prompt.',
  },
  {
    id: 'gao-2020',
    title: 'The Pile: An 800GB Dataset of Diverse Text for Language Modeling',
    authors: 'L. Gao, S. Biderman, S. Black, L. Golding, T. Hoppe, et al.',
    year: 2020,
    venue: 'arXiv',
    identifier: 'arXiv:2101.00027',
    contribution: 'Assembled the Pile from 22 sources, the training data of GPT-Neo and Pythia.',
  },
  {
    id: 'black-2021',
    title: 'GPT-Neo: Large Scale Autoregressive Language Modeling with Mesh-Tensorflow',
    authors: 'S. Black, L. Gao, P. Wang, C. Leahy, S. Biderman',
    year: 2021,
    venue: 'EleutherAI software release (Zenodo)',
    identifier: 'doi:10.5281/zenodo.5297715',
    contribution:
      'Released GPT-Neo, open models with the GPT-3 layout that alternate full attention with local attention over 256 tokens.',
  },
  {
    id: 'su-2021',
    title: 'RoFormer: Enhanced Transformer with Rotary Position Embedding',
    authors: 'J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu',
    year: 2021,
    venue: 'arXiv',
    identifier: 'arXiv:2104.09864',
    contribution:
      'Introduced rotary position embeddings, which rotate queries and keys by an angle set by position so attention depends on relative distance.',
  },
  {
    id: 'wang-2021',
    title: 'GPT-J-6B: A 6 Billion Parameter Autoregressive Language Model',
    authors: 'B. Wang, A. Komatsuzaki',
    year: 2021,
    venue: 'Software release',
    identifier: null,
    contribution:
      'Computed attention and the feed-forward layer from the same input and added both to the residual stream at once.',
  },
  {
    id: 'swin-2022',
    title: 'Swin Transformer V2: Scaling Up Capacity and Resolution',
    authors: 'Z. Liu, H. Hu, Y. Lin, Z. Yao, Z. Xie, Y. Wei, et al.',
    year: 2022,
    venue: 'CVPR 2022',
    identifier: 'arXiv:2111.09883',
    contribution:
      'Normalized the output of each residual branch before adding it back, which keeps activations stable in large models. OLMo 2 places its norms the same way.',
  },
  {
    id: 'hoffmann-2022',
    title: 'Training Compute-Optimal Large Language Models',
    authors: 'J. Hoffmann, S. Borgeaud, A. Mensch, E. Buchatskaya, T. Cai, et al.',
    year: 2022,
    venue: 'arXiv',
    identifier: 'arXiv:2203.15556',
    contribution:
      'Found that for a fixed compute budget, parameters and training tokens should grow together, about 20 tokens per parameter.',
  },
  {
    id: 'black-2022',
    title: 'GPT-NeoX-20B: An Open-Source Autoregressive Language Model',
    authors: 'S. Black, S. Biderman, E. Hallahan, Q. Anthony, L. Gao, et al.',
    year: 2022,
    venue: 'BigScience Workshop on Challenges & Perspectives in Creating Large Language Models',
    identifier: 'arXiv:2204.06745',
    contribution:
      'Introduced the GPT-NeoX layout used by Pythia: rotary embeddings on part of each head and parallel attention and feed-forward layers.',
  },
  {
    id: 'zhang-2022',
    title: 'OPT: Open Pre-trained Transformer Language Models',
    authors: 'S. Zhang, S. Roller, N. Goyal, M. Artetxe, M. Chen, et al.',
    year: 2022,
    venue: 'arXiv',
    identifier: 'arXiv:2205.01068',
    contribution:
      'Released OPT, decoders from 125M to 175B parameters that follow GPT-3, with their training logbook.',
  },
  {
    id: 'dehghani-2023',
    title: 'Scaling Vision Transformers to 22 Billion Parameters',
    authors: 'M. Dehghani, J. Djolonga, B. Mustafa, P. Padlewski, J. Heek, et al.',
    year: 2023,
    venue: 'ICML 2023',
    identifier: 'arXiv:2302.05442',
    contribution:
      'Normalized queries and keys before attention (QK-norm), which stops attention logits from growing out of control in large models.',
  },
  {
    id: 'touvron-2023',
    title: 'LLaMA: Open and Efficient Foundation Language Models',
    authors: 'H. Touvron, T. Lavril, G. Izacard, X. Martinet, M.-A. Lachaux, et al.',
    year: 2023,
    venue: 'arXiv',
    identifier: 'arXiv:2302.13971',
    contribution:
      'Introduced the Llama layout most small models now copy: pre-norm with RMSNorm, SwiGLU feed-forward layers and rotary position embeddings.',
  },
  {
    id: 'biderman-2023',
    title: 'Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling',
    authors: 'S. Biderman, H. Schoelkopf, Q. Anthony, H. Bradley, K. O’Brien, et al.',
    year: 2023,
    venue: 'ICML 2023',
    identifier: 'arXiv:2304.01373',
    contribution:
      'Released Pythia, 16 models from 70M to 12B parameters trained on the same data in the same order, with checkpoints saved during training.',
  },
  {
    id: 'ainslie-2023',
    title: 'GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints',
    authors: 'J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, S. Sanghai',
    year: 2023,
    venue: 'EMNLP 2023',
    identifier: 'arXiv:2305.13245',
    contribution:
      'Introduced grouped-query attention: groups of query heads share a key and value head, between multi-head and multi-query attention.',
  },
  {
    id: 'touvron-2023-llama2',
    title: 'Llama 2: Open Foundation and Fine-Tuned Chat Models',
    authors: 'H. Touvron, L. Martin, K. Stone, P. Albert, A. Almahairi, et al.',
    year: 2023,
    venue: 'arXiv',
    identifier: 'arXiv:2307.09288',
    contribution:
      'Released Llama 2, keeping the Llama layout with grouped-query attention in the larger models. TinyLlama reuses its layout and tokenizer.',
  },
  {
    id: 'zhang-2024',
    title: 'TinyLlama: An Open-Source Small Language Model',
    authors: 'P. Zhang, G. Zeng, T. Wang, W. Lu',
    year: 2024,
    venue: 'arXiv',
    identifier: 'arXiv:2401.02385',
    contribution:
      'Trained a 1.1B-parameter model with the Llama 2 layout on about 3 trillion tokens, far more than compute-optimal for its size.',
  },
  {
    id: 'groeneveld-2024',
    title: 'OLMo: Accelerating the Science of Language Models',
    authors: 'D. Groeneveld, I. Beltagy, P. Walsh, A. Bhagia, R. Kinney, et al.',
    year: 2024,
    venue: 'ACL 2024',
    identifier: 'arXiv:2402.00838',
    contribution:
      'Released OLMo with its training data, code, logs and checkpoints, so every step of training can be studied.',
  },
  {
    id: 'liu-2024',
    title: 'MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases',
    authors: 'Z. Liu, C. Zhao, F. Iandola, C. Lai, Y. Tian, et al.',
    year: 2024,
    venue: 'ICML 2024',
    identifier: 'arXiv:2402.14905',
    contribution:
      'Found that small models do better deep and thin, with grouped-query attention and shared embeddings.',
  },
  {
    id: 'penedo-2024',
    title: 'The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale',
    authors: 'G. Penedo, H. Kydlíček, L. B. Allal, A. Lozhkov, M. Mitchell, et al.',
    year: 2024,
    venue: 'NeurIPS 2024 Datasets and Benchmarks',
    identifier: 'arXiv:2406.17557',
    contribution:
      'Built FineWeb from Common Crawl and FineWeb-Edu, its educational subset, used to train the SmolLM models.',
  },
  {
    id: 'allal-2024',
    title: 'SmolLM: Blazingly Fast and Remarkably Powerful',
    authors: 'L. B. Allal, A. Lozhkov, E. Bakouch, L. von Werra, T. Wolf',
    year: 2024,
    venue: 'Hugging Face blog post',
    identifier: null,
    contribution:
      'Introduced SmolLM, models of 135M, 360M and 1.7B parameters trained on SmolLM-Corpus, a curated mix of educational web text, code and synthetic textbooks.',
  },
  {
    id: 'yang-2024',
    title: 'Qwen2 Technical Report',
    authors: 'A. Yang, B. Yang, B. Hui, B. Zheng, B. Yu, et al.',
    year: 2024,
    venue: 'arXiv',
    identifier: 'arXiv:2407.10671',
    contribution:
      'Introduced Qwen2: Llama-style decoders with grouped-query attention and biases on the query, key and value projections.',
  },
  {
    id: 'qwen-2024',
    title: 'Qwen2.5 Technical Report',
    authors: 'Qwen Team (A. Yang, B. Yang, B. Zhang, B. Hui, B. Zheng, et al.)',
    year: 2024,
    venue: 'arXiv',
    identifier: 'arXiv:2412.15115',
    contribution:
      'Introduced Qwen2.5, keeping the Qwen2 layout and training on 18 trillion tokens.',
  },
  {
    id: 'olmo-2024',
    title: '2 OLMo 2 Furious',
    authors: 'Team OLMo (P. Walsh, L. Soldaini, D. Groeneveld, K. Lo, et al.)',
    year: 2024,
    venue: 'arXiv',
    identifier: 'arXiv:2501.00656',
    contribution:
      'Introduced OLMo 2, which normalizes each sublayer’s output and its queries and keys for stable training, with all data and code released.',
  },
  {
    id: 'allal-2025',
    title: 'SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model',
    authors: 'L. B. Allal, A. Lozhkov, E. Bakouch, G. M. Blázquez, G. Penedo, et al.',
    year: 2025,
    venue: 'arXiv',
    identifier: 'arXiv:2502.02737',
    contribution:
      'Introduced SmolLM2, trained on about 11 trillion tokens in stages that shift the mix of web, code, math and new curated datasets.',
  },
  {
    id: 'qwen-2025',
    title: 'Qwen3 Technical Report',
    authors: 'Qwen Team (A. Yang, A. Li, B. Yang, B. Zhang, B. Hui, et al.)',
    year: 2025,
    venue: 'arXiv',
    identifier: 'arXiv:2505.09388',
    contribution:
      'Introduced Qwen3, which drops the query, key and value biases of Qwen2 and adds QK-norm.',
  },
];

export const PAPERS: ReadonlyMap<string, Paper> = new Map(
  PAPER_LIST.map((paper) => [paper.id, paper]),
);

/** Paper IDs for each built-in model, by the model's identifier. */
const LINEAGE: Record<string, { introduced: string[]; foundations: string[] }> = {
  'mark-i-perceptron': {
    introduced: ['rosenblatt-1958', 'hay-1960'],
    foundations: ['mcculloch-pitts-1943', 'hebb-1949'],
  },
  nettalk: {
    introduced: ['sejnowski-1987'],
    foundations: ['rosenblatt-1958', 'minsky-papert-1969', 'rumelhart-1986'],
  },
  'lenet-1989': {
    introduced: ['lecun-1989'],
    foundations: ['hubel-wiesel-1962', 'fukushima-1980', 'rumelhart-1986'],
  },
  'lenet-5': {
    introduced: ['lecun-1998'],
    foundations: [
      'hubel-wiesel-1962',
      'fukushima-1980',
      'rumelhart-1986',
      'lecun-1989',
      'lecun-1990',
    ],
  },
  alexnet: {
    introduced: ['krizhevsky-2012'],
    foundations: ['lecun-1998', 'deng-2009', 'nair-2010', 'ciresan-2011', 'hinton-2012'],
  },
  seq2seq: {
    introduced: ['sutskever-2014'],
    foundations: ['hochreiter-1997', 'graves-2013', 'kalchbrenner-2013', 'cho-2014'],
  },
  'vgg-16': {
    introduced: ['simonyan-2014'],
    foundations: ['deng-2009', 'krizhevsky-2012', 'sermanet-2014', 'zeiler-2014'],
  },
  'resnet-50': {
    introduced: ['he-2015'],
    foundations: [
      'szegedy-2014',
      'simonyan-2014',
      'he-2015-delving',
      'ioffe-2015',
      'srivastava-2015',
    ],
  },
  transformer: {
    introduced: ['vaswani-2017'],
    foundations: [
      'sutskever-2014',
      'bahdanau-2014',
      'he-2015',
      'sennrich-2016',
      'ba-2016',
      'press-2017',
    ],
  },
  'openai-community/openai-gpt': {
    introduced: ['radford-2018'],
    foundations: [
      'dai-2015',
      'zhu-2015',
      'sennrich-2016',
      'hendrycks-2016',
      'vaswani-2017',
      'liu-2018',
      'howard-2018',
      'peters-2018',
    ],
  },
  'google-bert/bert-base-uncased': {
    introduced: ['devlin-2018'],
    foundations: [
      'zhu-2015',
      'hendrycks-2016',
      'wu-2016',
      'vaswani-2017',
      'peters-2018',
      'radford-2018',
    ],
  },
  'openai-community/gpt2': {
    introduced: ['radford-2019'],
    foundations: [
      'sennrich-2016',
      'he-2016-identity',
      'press-2017',
      'vaswani-2017',
      'radford-2018',
    ],
  },
  'openai-community/gpt2-medium': {
    introduced: ['radford-2019'],
    foundations: [
      'sennrich-2016',
      'he-2016-identity',
      'press-2017',
      'vaswani-2017',
      'radford-2018',
    ],
  },
  'EleutherAI/gpt-neo-125m': {
    introduced: ['black-2021'],
    foundations: ['radford-2019', 'child-2019', 'brown-2020', 'gao-2020'],
  },
  'facebook/opt-125m': {
    introduced: ['zhang-2022'],
    foundations: ['vaswani-2017', 'radford-2019', 'brown-2020'],
  },
  'facebook/opt-350m': {
    introduced: ['zhang-2022'],
    foundations: ['vaswani-2017', 'radford-2019', 'brown-2020'],
  },
  'EleutherAI/pythia-160m': {
    introduced: ['biderman-2023'],
    foundations: ['brown-2020', 'gao-2020', 'su-2021', 'wang-2021', 'black-2022'],
  },
  'EleutherAI/pythia-410m': {
    introduced: ['biderman-2023'],
    foundations: ['brown-2020', 'gao-2020', 'su-2021', 'wang-2021', 'black-2022'],
  },
  'TinyLlama/TinyLlama_v1.1': {
    introduced: ['zhang-2024'],
    foundations: [
      'zhang-2019',
      'shazeer-2020',
      'su-2021',
      'hoffmann-2022',
      'ainslie-2023',
      'touvron-2023',
      'touvron-2023-llama2',
    ],
  },
  'HuggingFaceTB/SmolLM-135M': {
    introduced: ['allal-2024'],
    foundations: ['press-2017', 'ainslie-2023', 'touvron-2023', 'liu-2024', 'penedo-2024'],
  },
  'HuggingFaceTB/SmolLM2-135M': {
    introduced: ['allal-2025'],
    foundations: ['ainslie-2023', 'touvron-2023', 'liu-2024', 'penedo-2024', 'allal-2024'],
  },
  'HuggingFaceTB/SmolLM2-360M': {
    introduced: ['allal-2025'],
    foundations: ['ainslie-2023', 'touvron-2023', 'liu-2024', 'penedo-2024', 'allal-2024'],
  },
  'Qwen/Qwen2.5-0.5B': {
    introduced: ['qwen-2024'],
    foundations: [
      'zhang-2019',
      'shazeer-2020',
      'su-2021',
      'ainslie-2023',
      'touvron-2023',
      'yang-2024',
    ],
  },
  'Qwen/Qwen3-0.6B': {
    introduced: ['qwen-2025'],
    foundations: [
      'zhang-2019',
      'shazeer-2020',
      'su-2021',
      'ainslie-2023',
      'dehghani-2023',
      'yang-2024',
      'qwen-2024',
    ],
  },
  'allenai/OLMo-2-0425-1B': {
    introduced: ['olmo-2024'],
    foundations: [
      'zhang-2019',
      'shazeer-2020',
      'su-2021',
      'swin-2022',
      'dehghani-2023',
      'touvron-2023',
      'groeneveld-2024',
    ],
  },
};

function paper(id: string): Paper {
  const found = PAPERS.get(id);
  if (!found) throw new Error(`No paper ${id}`);
  return found;
}

/** The papers behind a built-in model, or null for models TrainLoss has no record of. */
export function papersFor(modelId: string): ModelPapers | null {
  const entry = LINEAGE[modelId];
  if (!entry) return null;
  const byYear = (a: Paper, b: Paper) => a.year - b.year;
  return {
    introduced: entry.introduced.map(paper),
    foundations: entry.foundations.map(paper).sort(byYear),
  };
}

/** Every model with a paper record, for checks. */
export const MODELS_WITH_PAPERS: readonly string[] = Object.keys(LINEAGE);

const ARXIV = /^arXiv:(\d{4}\.\d{4,5})(v\d+)?$/;

/** Where an open copy of the paper can be read, or null when there is none. */
export function paperPdf(paper: Pick<Paper, 'identifier' | 'pdf'>): string | null {
  if (paper.pdf) return paper.pdf;
  const arxiv = paper.identifier ? ARXIV.exec(paper.identifier) : null;
  return arxiv ? `https://arxiv.org/pdf/${arxiv[1]}${arxiv[2] ?? ''}` : null;
}
