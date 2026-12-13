// Reference database: pinned fingerprints of known checkpoints, loadable in Node and the browser.
import { fromJSON, toJSON } from './fpio.js';
                                      

                                       
                                                                                           
                    
                           
 

                                                                        

export function serializeDb(refs            )         {
  return JSON.stringify({ version: 1, created: new Date().toISOString(), refs: refs.map((r) => ({ ...r, fp: toJSON(r.fp) })) });
}

export function parseDb(text        )        {
  const j = JSON.parse(text);
  return { ...j, refs: j.refs.map((r     ) => ({ ...r, fp: fromJSON(r.fp) })) };
}
