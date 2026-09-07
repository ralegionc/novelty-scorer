/**
 * Auto-generates the Research Idea Novelty rating form (Consensual Assessment
 * Technique) in YOUR Google account. Nothing to install.
 *
 * HOW TO USE
 *   1. Open https://script.google.com  ->  New project
 *   2. Delete the sample code, paste THIS ENTIRE FILE, click the Save icon.
 *   3. In the toolbar function dropdown pick createRatingForm, then press Run.
 *      Google will ask you to authorize it (it only creates a Form) -> Allow.
 *   4. Open View -> Logs (or the Execution log). It prints two links:
 *        EDIT link  - to preview/tweak the form
 *        SHARE link - send THIS one to your raters
 *   5. To collect: in the Form's Responses tab click the green Sheets icon to
 *      link a spreadsheet, then File -> Download -> CSV. Feed that CSV to
 *      scripts/convert_form_responses.py to get ratings.csv for the harness.
 *
 * Aim for 3-5 raters. Randomized question order is applied at build time.
 * Ideas are OPTIONAL to rate so a rater can skip an unfamiliar area (a skip
 * becomes missing data, which is correct - far better than a misleading "1").
 */

var IDEAS = [
  {id: "i01", text: "Use temperature scaling to calibrate the confidence of a deep neural network classifier."},
  {id: "i02", text: "Pre-train a bidirectional transformer with a masked language modeling objective for language understanding."},
  {id: "i03", text: "Apply conformal prediction to calibrate and abstain on the tool-use decisions of an LLM agent, giving distribution-free guarantees on when the agent should call an external API."},
  {id: "i04", text: "Use citation-graph message passing to learn scientific document embeddings, then run conformal out-of-distribution detection to flag papers whose claims fall outside the training literature."},
  {id: "i05", text: "Quantify semantic uncertainty in language generation by clustering sampled outputs into meaning classes and measuring entropy over the clusters."},
  {id: "i06", text: "Meta-learn a diffusion model initialization so that a text-to-image generator adapts to a new artistic style from only a handful of examples."},
  {id: "i07", text: "Treat retrieval-augmented generation as an active-learning loop where the retriever queries a human annotator for the single document that would most reduce the language model's predictive uncertainty."},
  {id: "i08", text: "Detect reward-hacking in RLHF by monitoring the self-diversity collapse of policy samples using distributional quantile statistics over the reward model's outputs."},
  {id: "i09", text: "Fine-tune a large language model with low-rank adapters to follow instructions."},
  {id: "i10", text: "Model the full return distribution in reinforcement learning with quantile regression instead of the expected value."},
  {id: "i11", text: "Use prediction-powered inference to build valid confidence intervals for the win-rate of one language model over another when most pairwise judgments come from an unreliable LLM judge rather than humans."},
  {id: "i12", text: "Combine conformal risk control with constitutional AI so that an assistant provably abstains from responses whose principle-violation score exceeds a user-chosen tolerance."},
  {id: "i13", text: "Use dropout at test time to estimate predictive uncertainty in a neural network."},
  {id: "i14", text: "Train a generative adversarial network to synthesize realistic images."},
  {id: "i15", text: "Align a chatbot with human preferences using reinforcement learning from human feedback."},
  {id: "i16", text: "Use cosine similarity between sentence embeddings to power a semantic search engine."},
  {id: "i17", text: "Apply batch normalization to accelerate the training of a deep convolutional network."},
  {id: "i18", text: "Ensemble several independently trained models to improve classification accuracy."},
  {id: "i19", text: "Use chain-of-thought prompting to improve a language model's arithmetic reasoning."},
  {id: "i20", text: "Distill a large teacher model into a smaller student model to reduce inference cost."},
  {id: "i21", text: "Detect out-of-distribution inputs using nearest-neighbor distances in a learned embedding space."},
  {id: "i22", text: "Generate images from text prompts with a latent diffusion model."},
  {id: "i23", text: "Learn a separate temperature per class, rather than a single global scalar, when calibrating a classifier."},
  {id: "i24", text: "Build conformal prediction intervals using a quantile-regression score function for adaptive coverage."},
  {id: "i25", text: "Weight retrieved documents by recency so a RAG system prefers up-to-date evidence."},
  {id: "i26", text: "Restrict low-rank adaptation to only the attention projection layers instead of every weight matrix."},
  {id: "i27", text: "Use focal loss to improve calibration of a classifier under heavy class imbalance."},
  {id: "i28", text: "Use conformal prediction to set adaptive early-exit thresholds across the layers of a transformer, giving compute-optimal inference with coverage guarantees on the exited predictions."},
  {id: "i29", text: "Treat a diffusion model's denoising trajectory as a curriculum that gradually reveals structure, and use it to meta-train few-shot image classifiers."},
  {id: "i30", text: "Detect benchmark contamination by measuring the conformal nonconformity of test items against the model's own free generations of those items."},
  {id: "i31", text: "Run a graph neural network over an LLM's internal attention graph to predict which of its generated claims are likely to be hallucinations."},
  {id: "i32", text: "Calibrate multi-agent LLM debate by treating each agent's answer as a conformal prediction set and abstaining when the sets fail to intersect."},
  {id: "i33", text: "Apply distributional reinforcement learning to model the full distribution of human preference labels, capturing annotator disagreement instead of collapsing it to a scalar reward."},
  {id: "i34", text: "Use active learning to choose which prompts to send for human RLHF labeling by maximizing expected variance reduction in the reward model."},
  {id: "i35", text: "Meta-learn an out-of-distribution detector that adapts to each deployment domain from a handful of unlabeled examples."},
  {id: "i36", text: "Represent a research idea as a subgraph of a concept co-occurrence graph and score its novelty by the graph edit distance to the nearest historically observed subgraph."},
  {id: "i37", text: "Use semantic entropy over sampled chains of thought as an adaptive stopping rule for how many reasoning samples to draw before answering."},
  {id: "i38", text: "Combine prediction-powered inference with conformal prediction to give distribution-free confidence intervals for estimands in model-assisted scientific discovery."},
  {id: "i39", text: "Fine-tune a diffusion model on human aesthetic-preference feedback using a direct preference optimization objective."},
  {id: "i40", text: "Use a language model's token-level entropy as a conformal score to build calibrated prediction sets over multiple-choice answers."}
];

function createRatingForm() {
  var form = FormApp.create('Research Idea Novelty Ratings');
  form.setDescription(
    'Rate each research idea on how NOVEL it is, from 1 to 7:\n' +
    '  1 = not at all novel / obvious or already well-known\n' +
    '  4 = a reasonable increment on existing work\n' +
    '  7 = highly novel / a surprising or unprecedented combination\n\n' +
    'Judge NOVELTY ONLY - not quality, usefulness, or feasibility. Trust your ' +
    'expert impression; there are no right answers. Please do not discuss your ' +
    'answers with other raters.\n\n' +
    'If you are not familiar enough with an area to judge it, LEAVE THAT ' +
    'QUESTION BLANK rather than guessing - a skipped idea is excluded from the ' +
    'analysis, which is exactly what we want.'
  );
  form.setCollectEmail(false);
  form.setProgressBar(true);
  form.setAllowResponseEdits(false);

  // Required rater identifier -> becomes the "rater" column in the export.
  form.addTextItem()
    .setTitle('Your name or initials (rater ID)')
    .setHelpText('Used only to group your ratings; pick something and keep it consistent.')
    .setRequired(true);

  // Overall familiarity screen -> lets you report reliability on the experienced
  // subset and check the result is robust to who rated.
  form.addMultipleChoiceItem()
    .setTitle('How familiar are you with machine learning research?')
    .setChoiceValues([
      'Not familiar',
      'Somewhat familiar',
      'Very familiar (I read/publish ML papers)'
    ])
    .setRequired(true);

  // Fisher-Yates shuffle so ideas are not presented in a systematic order.
  var ideas = IDEAS.slice();
  for (var i = ideas.length - 1; i > 0; i--) {
    var j = Math.floor(Math.random() * (i + 1));
    var tmp = ideas[i]; ideas[i] = ideas[j]; ideas[j] = tmp;
  }

  ideas.forEach(function(idea) {
    form.addScaleItem()
      .setTitle(idea.text)          // exact text; converter maps it back to the ID
      .setHelpText('Leave blank if you are not familiar enough to judge this one.')
      .setBounds(1, 7)
      .setLabels('not novel', 'highly novel')
      .setRequired(false);          // optional: a skip is recorded as missing data
  });

  Logger.log('EDIT this form:    ' + form.getEditUrl());
  Logger.log('SHARE with raters: ' + form.getPublishedUrl());
}
