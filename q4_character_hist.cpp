#include <functional>
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <unordered_map>
#include <vector>
#include <string>
#include <omp.h>
using namespace std;

using Perm = array<uint8_t,16>;

void gen_perms4(vector<array<int,4>>& out) {
    array<int,4> p{0,1,2,3};
    do { out.push_back(p); } while(next_permutation(p.begin(),p.end()));
}
uint64_t cycle_key(const Perm& p){
    bool vis[16]={}; int lens[16]; int n=0;
    for(int i=0;i<16;i++) if(!vis[i]){
        int j=i,l=0;
        while(!vis[j]){vis[j]=true; l++; j=p[j];}
        lens[n++]=l;
    }
    sort(lens,lens+n,greater<int>());
    uint64_t key=0;
    for(int i=0;i<n;i++) key |= (uint64_t)(lens[i]&15) << (4*i);
    // length-16 is encoded by zero; it can only be the sole cycle.
    return key;
}
int main(int argc,char**argv){
    string repfile = argc>1 ? argv[1] : "/mnt/data/q4_double_coset_reps.txt";
    ifstream fin(repfile); if(!fin){cerr<<"cannot open reps\n";return 2;}
    vector<Perm> reps(43);
    for(int r=0;r<43;r++){
        int idx; fin>>idx;
        for(int i=0;i<16;i++){int x;fin>>x;reps[idx][i]=(uint8_t)x;}
    }
    vector<array<int,4>> p4; gen_perms4(p4);
    if(p4.size()!=24){cerr<<"perm generation error\n";return 2;}
    // Enumerate partitions of 16 as sorted cycle lengths, with a 4-bit packed key.
    vector<uint64_t> keys;
    function<void(int,int,vector<int>&)> genpart = [&](int rem,int maxp,vector<int>& cur){
        if(rem==0){uint64_t k=0;for(size_t t=0;t<cur.size();t++)k|=(uint64_t)(cur[t]&15)<<(4*t);keys.push_back(k);return;}
        for(int x=min(rem,maxp);x>=1;--x){cur.push_back(x);genpart(rem-x,x,cur);cur.pop_back();}
    };
    vector<int> cur;genpart(16,16,cur);
    unordered_map<uint64_t,int> keyidx; keyidx.reserve(512);
    for(int i=0;i<(int)keys.size();i++)keyidx[keys[i]]=i;
    // Special packed code 0 is (16), not the empty partition.
    if(keys.size()!=231){cerr<<"partition count="<<keys.size()<<"\n";return 2;}
    const long long H=7962624LL;
    vector<vector<long long>> hist(43,vector<long long>(keys.size(),0));
    #pragma omp parallel for schedule(dynamic,1)
    for(int gi=0;gi<43;gi++){
        auto &hh=hist[gi];
        for(int ib=0;ib<24;ib++){
          const auto &bp=p4[ib];
          for(int i0=0;i0<24;i0++)for(int i1=0;i1<24;i1++)
          for(int i2=0;i2<24;i2++)for(int i3=0;i3<24;i3++){
              const int locids[4]={i0,i1,i2,i3};
              Perm h, gh;
              for(int b=0;b<4;b++){
                  const auto &lp=p4[locids[b]];
                  for(int a=0;a<4;a++) h[4*b+a]=(uint8_t)(4*bp[b]+lp[a]);
              }
              for(int a=0;a<16;a++) gh[a]=reps[gi][h[a]];
              uint64_t key=cycle_key(gh);
              auto it=keyidx.find(key);
              if(it==keyidx.end()){
                  #pragma omp critical
                  cerr<<"unknown key "<<key<<"\n";
              } else hh[it->second]++;
          }
        }
    }
    cerr<<"H size per rep = "<<H<<", cycle types="<<keys.size()<<"\n";
    for(int gi=0;gi<43;gi++){
        long long sum=accumulate(hist[gi].begin(),hist[gi].end(),0LL);
        if(sum!=H){cerr<<"bad sum for D"<<gi<<" "<<sum<<"\n";return 3;}
        for(int k=0;k<(int)keys.size();k++) if(hist[gi][k])
            cout<<gi<<" "<<keys[k]<<" "<<hist[gi][k]<<"\n";
    }
    return 0;
}
