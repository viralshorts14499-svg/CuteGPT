// index.js

const express = require('express');
const { GPT2LMHeadModel, GPT2Tokenizer } = require('@huggingface/transformers');
const app = express();
const port = process.env.PORT || 3000;

// Initialize the GPT-2 model and tokenizer
const model = GPT2LMHeadModel.from_pretrained("gpt2");
const tokenizer = GPT2Tokenizer.from_pretrained("gpt2");

app.use(express.json());

// Endpoint to generate text
app.post('/generate', async (req, res) => {
  const { text } = req.body;
  
  // Tokenize input text
  const inputs = tokenizer.encode(text, { return_tensors: 'pt' });
  
  // Generate text from model
  const output = await model.generate(inputs, { max_length: 100, num_return_sequences: 1 });
  const generatedText = tokenizer.decode(output[0], { skip_special_tokens: true });

  res.json({ generated_text: generatedText });
});

// Start the server
app.listen(port, () => {
  console.log(`Server running at http://localhost:${port}`);
});
