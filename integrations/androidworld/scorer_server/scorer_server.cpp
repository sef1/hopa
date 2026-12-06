// Scorer server for the HOPA Decision Model (GGUF, CPU), built on llama.cpp (we used build b12534).
// Start: scorer_server <model.gguf> <threads>. First stdout line: READY.
// stdin line: hex(goal)\thex(hist)\thex(screen)\thex(cand)...   (texts already carry their
// 'task: ' / ' | prior_actions: ' / ' | screen: ' / 'candidate: ' prefixes; see train_prep/shared_policy.py)
// stdout line: "OK <ms> <history_trimmed> <prefix_tokens> <score>..." or "ERR <reason>".
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
using namespace std;
static string unhex(const string&l){string t;for(size_t i=0;i+1<l.size();i+=2)t.push_back((char)stoi(l.substr(i,2),nullptr,16));return t;}
static vector<string> split(const string&s,char d){vector<string> o;string c;for(char ch:s){if(ch==d){o.push_back(c);c.clear();}else c.push_back(ch);}o.push_back(c);return o;}
int main(int argc,char**argv){
  if(argc<3){fprintf(stderr,"usage: model threads\n");return 2;}
  llama_backend_init();
  llama_model_params mp=llama_model_default_params();mp.n_gpu_layers=0;
  llama_model*model=llama_model_load_from_file(argv[1],mp);if(!model){fprintf(stderr,"load fail\n");return 1;}
  int threads=atoi(argv[2]);
  llama_context_params cp=llama_context_default_params();
  cp.n_ctx=512;cp.n_batch=8192;cp.n_ubatch=8192;cp.n_seq_max=min<size_t>(64,llama_max_parallel_sequences());cp.embeddings=true;cp.pooling_type=LLAMA_POOLING_TYPE_RANK;cp.n_threads=threads;cp.n_threads_batch=threads;
  llama_context*ctx=llama_init_from_model(model,cp);if(!ctx){fprintf(stderr,"ctx fail\n");return 1;}
  const llama_vocab*v=llama_model_get_vocab(model);
  llama_token BOS=llama_vocab_bos(v),EOS=llama_vocab_eos(v);
  llama_memory_t mem=llama_get_memory(ctx);
  const int encLimit=min<int>(llama_n_batch(ctx),llama_n_ubatch(ctx));
  auto tokz=[&](const string&t){vector<llama_token> k;if(t.empty())return k;int n=-llama_tokenize(v,t.c_str(),t.size(),nullptr,0,false,false);if(n>0){k.resize(n);int g=llama_tokenize(v,t.c_str(),t.size(),k.data(),k.size(),false,false);k.resize(g<0?0:g);}return k;};
  fprintf(stderr,"bos=%d eos=%d n_seq_max=%u\n",BOS,EOS,cp.n_seq_max);
  puts("READY");fflush(stdout);
  string line;
  while(getline(cin,line)){
    auto f=split(line,'\t');
    if(f.size()<5){puts("ERR need >=2 candidates");fflush(stdout);continue;}
    auto goal=tokz(unhex(f[0]));if(goal.size()>80)goal.resize(80);
    auto hist=tokz(unhex(f[1]));
    auto scr=tokz(unhex(f[2]));if(scr.size()>192)scr.resize(192);
    vector<vector<llama_token>> cands;size_t maxc=0;
    for(size_t i=3;i<f.size();i++){auto c=tokz(unhex(f[i]));if(c.size()>77)c.resize(77);vector<llama_token> s;s.push_back(EOS);s.insert(s.end(),c.begin(),c.end());s.push_back(EOS);maxc=max(maxc,s.size());cands.push_back(s);}
    // keep prefix+longest candidate inside n_ctx: trim history from the left, then screen
    size_t budget=500>maxc?500-maxc:0;
    vector<llama_token> pre;pre.push_back(BOS);pre.insert(pre.end(),goal.begin(),goal.end());
    size_t room=budget>pre.size()?budget-pre.size():0;
    int trimmed=0;
    if(hist.size()+scr.size()>room){trimmed=1;size_t hroom=room>scr.size()?room-scr.size():0;if(hist.size()>hroom)hist.erase(hist.begin(),hist.end()-hroom);if(hist.size()+scr.size()>room)scr.resize(room>hist.size()?room-hist.size():0);}
    pre.insert(pre.end(),hist.begin(),hist.end());pre.insert(pre.end(),scr.begin(),scr.end());
    int nC=cands.size();size_t P=pre.size();size_t S=0;for(auto&c:cands)S+=c.size();
    vector<float> scores(nC,-1e6f);
    auto t0=chrono::steady_clock::now();
    bool ok=true;
    // Every step is scored in packed chunks. Each chunk shares one copy of the prefix (prefix tokens belong to all
    // sequences of the chunk, candidates see only prefix+themselves), at most n_seq_max candidates and at most encLimit tokens per chunk.
    // No candidate is dropped or truncated; if one candidate cannot fit a batch on its own the step fails (ERR) instead.
    for(int c0=0;c0<nC&&ok;){
      size_t T=P;int c1=c0;
      while(c1<nC&&(c1-c0)<(int)cp.n_seq_max&&(int)(T+cands[c1].size())<=encLimit){T+=cands[c1].size();c1++;}
      if(c1==c0){ok=false;break;}
      int k=c1-c0;
      if(mem)llama_memory_clear(mem,true);
      llama_batch b=llama_batch_init((int)T,0,k);
      for(size_t p=0;p<P;p++){b.token[p]=pre[p];b.pos[p]=p;b.n_seq_id[p]=k;for(int s=0;s<k;s++)b.seq_id[p][s]=s;b.logits[p]=1;}
      size_t cur=P;
      for(int c=0;c<k;c++)for(size_t j=0;j<cands[c0+c].size();j++){b.token[cur]=cands[c0+c][j];b.pos[cur]=P+j;b.n_seq_id[cur]=1;b.seq_id[cur][0]=c;b.logits[cur]=1;cur++;}
      b.n_tokens=T;int rc=llama_model_has_encoder(model)?llama_encode(ctx,b):llama_decode(ctx,b);llama_batch_free(b);
      if(rc){ok=false;break;}
      for(int c=0;c<k;c++){const float*e=llama_get_embeddings_seq(ctx,c);if(!e){ok=false;break;}scores[c0+c]=e[0];}
      if(mem)llama_memory_clear(mem,true);
      c0=c1;
    }
    if(mem)llama_memory_clear(mem,true);
    double ms=chrono::duration<double,milli>(chrono::steady_clock::now()-t0).count();
    if(!ok){puts("ERR eval failed");fflush(stdout);continue;}
    printf("OK %.2f %d %zu",ms,trimmed,P);for(float s:scores)printf(" %.6f",s);printf("\n");fflush(stdout);
  }
  llama_free(ctx);llama_model_free(model);llama_backend_free();return 0;}
