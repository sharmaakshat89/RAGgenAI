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
    model: 'gemini-2.5-flash',                                                                                         //INITIALISING THE MODEL
    temperature: 0.3, 
});


const pinecone = new Pinecone();
const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);                                                // configured pinecone after importing


const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: 'gemini-embedding-001',
    });                                                                                                              //configure embedding and then





async function chatting(question) {
        const queryVector = await embeddings.embedQuery(question);                                                           //conv the question/query to vector

        const searchResults = await pineconeIndex.query({                                                                   // now search in pinecone db and get top 10 results
            topK: 10,                                                                                                       //ASKING FOR top ten results
            vector: queryVector,                                                                                            // tell the vector WHAT U  want to search against
            includeMetadata: true,
        });

        const context = searchResults.matches
                .map(match => match.metadata.text)
                .join("\n\n---\n\n");                                                                           // got the search result and extract the text from metadata
                                                                                                                //telling the model use only the context and data i give u .                                                                                                            // dont assume based on ur pre-trained knowledge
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

        const chain = RunnableSequence.from([                             //makes a chain : runs several steps , passing output of one step to the next.
            promptTemplate,                                               //converts input into final prompt string
            model,                                                        //the model we selected
            new StringOutputParser(),                                     //converts resp of model into string/text                                                                         
        ]);

        const answer = await chain.invoke({                               //runs the chain u created above :  input → promptTemplate → model → outputParser → final answer
            context: context,                                             // these two inputs are given to prompt template, it conv it to a prompt which gives it to the model, which gives a resp which is then conv to a string via StringOutputParser() and stored in answer
            question: question,
        }); 
        console.log(answer);

}





async function main(){                                                 //first conv the question txt to vector via embedding then search vector db and get top 10 results
   const userProblem = readlineSync.question("Ask me anything--> ");
   await chatting(userProblem);
   main();
}

                                                                    // it will even get results for non technical words if those words exist in that pdf, even if it was not required



main()
/*
* `.env load` → `dotenv.config()` se API keys load hoti hain.

* `ChatGoogleGenerativeAI` initialise hota hai (`gemini-2.5-flash`, temp 0.3) → LLM jo answer generate karega.

* `Pinecone` connect hota hai → vector DB index select hota hai.

* `GoogleGenerativeAIEmbeddings` setup → text ko vector numbers mein convert karta hai.

* Program start → `readlineSync` user se question leta hai.

* Question `embedQuery()` se vector embedding ban jata hai.

* Vector `pineconeIndex.query()` ko diya jata hai → similar vectors search hote hain.

* `topK:10` → top 10 relevant matches milte hain.

* Results se `metadata.text` extract karke **context string** ban jati hai.

* `PromptTemplate` context + question se **final prompt** banata hai, AI ko sirf context use karne bolta hai.

* `RunnableSequence.from()` chain banata hai: `promptTemplate → model → StringOutputParser`.

* Flow: **input → prompt → Gemini response → clean text**.

* `.invoke({context, question})` chain run karta hai.

* `promptTemplate` prompt banata hai → `model` answer generate karta hai → `StringOutputParser` text clean karta hai.

* Final answer `answer` mein store hota hai aur `console.log()` se print hota hai.

* `main()` dubara call hota hai → program next questions ke liye loop karta hai.

 */



