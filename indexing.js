import * as dotenv from 'dotenv';
dotenv.config();
import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';
import { PineconeStore } from '@langchain/pinecone';


async function indexing(){

    const PDF_PATH = './Node.pdf';
    const pdfLoader = new PDFLoader(PDF_PATH);
    const rawDocs = await pdfLoader.load();
    // DEBUG 1 — check PDF loaded
    console.log("Raw docs loaded:", rawDocs.length);
    console.log("First 100 chars:", rawDocs[0]?.pageContent.slice(0,100));

    //for chunking

    const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200, //ex chunks made like : 1-1000 then 800-1800 then 1600-2600 then 2400-3400, so that context remains with the model as to what is going on
    });
    const chunkedDocs = await textSplitter.splitDocuments(rawDocs);
    // DEBUG 2 — check chunk creation
    console.log("Chunks created:", chunkedDocs.length);

    // embedding vectors corresponding to these chunks
    // embedding means converting these chunks of data/pages/text to multidimensional vectors
    const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: "gemini-embedding-001",
    });



    // DEBUG 3 — verify embeddings actually work
    const testEmbedding = await embeddings.embedQuery("hello world");
    console.log("Embedding dimension:", testEmbedding.length);
    

    //INITIALIZE PINECONE
    
    const pinecone = new Pinecone({
    apiKey: process.env.PINECONE_API_KEY,
    }); // first a pinecone const by using pinecone api key
    const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME); // then its index name using that const and index name used at pinecone website


    // add Embed Chunks to our vector DB i.e pinecone
    // in a single step chunk to embedding vector and then stored to pinecone

    
    await PineconeStore.fromDocuments(chunkedDocs, embeddings, {
    pineconeIndex,
    maxConcurrency: 5, // data going i vectorDb thru 5 pipes instead of one
    // max 5 for free pinecone users
    });




    console.log("Indexing finished");

}

indexing()





/*
Step-by-Step Logic

Load environment variables

dotenv.config() loads API keys from .env (Gemini + Pinecone).




Load the PDF

PDFLoader reads the PDF file and converts it into raw text documents.




Split the text into chunks

RecursiveCharacterTextSplitter breaks the document into smaller pieces (1000 characters each).

chunkOverlap keeps some shared text between chunks so context isn't lost.





Convert chunks into embeddings

GoogleGenerativeAIEmbeddings turns each chunk of text into a vector (numerical representation) using a Gemini embedding model.





Connect to Pinecone vector database

Initialize the Pinecone client and select the target index.




Store embeddings in Pinecone

PineconeStore.fromDocuments():

converts chunks → embeddings

stores them in the vector database.





Concurrency optimization

maxConcurrency: 5 sends multiple embedding requests at once to speed up indexing.

Result

The PDF is now indexed as vectors, enabling semantic search and RAG-based question answering later.

*/