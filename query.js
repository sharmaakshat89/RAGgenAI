import * as dotenv from 'dotenv';
dotenv.config();

import { GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI } from '@langchain/google-genai'; //turns text into number vectors so the AI can understand similarity between texts.
import { PromptTemplate } from '@langchain/core/prompts'; //lets your code talk to the Gemini AI model and get responses.
import { StringOutputParser } from '@langchain/core/output_parsers'; //a prompt template with blanks that you fill with data before sending to the AI.
import { RunnableSequence } from '@langchain/core/runnables';  // connects steps together (prompt → AI → output) so they run in order.
import { Pinecone } from '@pinecone-database/pinecone';
import readlineSync from 'readline-sync';
//using readline-sync to read user's resp



const model = new ChatGoogleGenerativeAI({//loading our model
    apiKey: process.env.GEMINI_API_KEY,
    model: 'gemini-2.5-flash',  
    temperature: 0.3, 
});


const pinecone = new Pinecone();// configured pinecone after importing
const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);


const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: 'gemini-embedding-001',
    });//configure embedding and then





async function chatting(question) {
const queryVector = await embeddings.embedQuery(question); //conv the question/query to vector


const searchResults = await pineconeIndex.query({  // now search in pinecone db and get top 10 results
    topK: 10, //top ten results
    vector: queryVector, // tell the vector u want to search against
    includeMetadata: true,
    });

    
    
const context = searchResults.matches
                   .map(match => match.metadata.text)
                   .join("\n\n---\n\n");// got the search result and extract the text from metadata
                   



//telling the model use only the context and data i give u . 
// dont assume based on ur pre-trained knowledge
const promptTemplate = PromptTemplate.fromTemplate(`                      
You are a helpful assistant answering questions based on the provided documentation.

Context from the documentation:
{context}

Question: {question}

Instructions:
- Answer the question using ONLY the information from the context above
- If the answer is not in the context, say "I don't have enough information to answer that question."
- Be concise and clear
- Use code examples from the context if relevant

Answer:
        `)


const chain = RunnableSequence.from([
            promptTemplate,
            model,
            new StringOutputParser(),// convert output in string format
        ]);
/*
context + question
↓
promptTemplate builds the final prompt
↓
Gemini model generates answer
↓
StringOutputParser converts response into plain text 


*/


const answer = await chain.invoke({/**
    context + question
↓
    PromptTemplate builds prompt
↓
    Gemini model generates response
↓
    OutputParser cleans response
↓
    final answer returned */
            context: context,
            question: question,
        }); 
/* 
1. Insert context + question into prompt
2. Send prompt to Gemini
3. Gemini generates answer
4. Convert answer into clean string
5. Store result in "answer"
*/

console.log(answer);

}

async function main(){ //first conv the question txt to vector via embedding then search vector db and get top 10 results
   const userProblem = readlineSync.question("Ask me anything--> ");
   await chatting(userProblem);
   main();
}

// it will even get results for non technical words if those words exist in that pdf, even if it was not required



main()




