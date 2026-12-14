// D8 routing on a depression-filled surface, with a Priority-Flood parent
// on every flat. Only ocean pixels are outlets. Row-major, north first.
#include <algorithm>
#include <cmath>
#include <queue>
#include <vector>
#include <functional>
using namespace std;
extern "C" int flood(int n, const float* z, const unsigned char* sea,
 float* level, int* to, int* area, int* basin, unsigned char* order, int* sequence){
    using Pair=pair<float,int>;
    priority_queue<Pair,vector<Pair>,greater<Pair>> heap;
    queue<int> pits;
    int N=n*n;
    auto neighbors=[&](int p,auto visit){
        int x=p%n,y=p/n;
        for(int v=max(0,y-1);v<=min(n-1,y+1);v++)
        for(int u=max(0,x-1);u<=min(n-1,x+1);u++)
            if(u!=x||v!=y) visit(v*n+u,u!=x&&v!=y);
    };
    for(int i=0;i<N;i++){
        to[i]=-2;
        if(sea[i]){
            level[i]=0; to[i]=-1;
            bool bank=false;
            neighbors(i,[&](int j,bool){bank|=!sea[j];});
            if(bank)heap.emplace(0,i);
        }
    }
    while(!heap.empty()||!pits.empty()){
        int p;
        if(!pits.empty()){p=pits.front();pits.pop();}
        else{p=heap.top().second;heap.pop();}
        neighbors(p,[&](int j,bool){
            if(to[j]!=-2)return;
            to[j]=p;
            level[j]=max(level[p],z[j]);
            if(z[j]<=level[p])pits.push(j);
            else heap.emplace(z[j],j);
        });
    }
    vector<unsigned char> count(N),ties(N);
    for(int i=0;i<N;i++){
        if(to[i]==-2)return -1;
        if(sea[i])continue;
        float best=0;
        neighbors(i,[&](int j,bool diag){
            float slope=(level[i]-level[j])*(diag?.70710678f:1.f);
            if(slope>best){to[i]=j;best=slope;}
        });
        count[to[i]]++;
        area[i]=1;
    }
    int tail=0;
    for(int i=0;i<N;i++)if(!count[i])sequence[tail++]=i;
    for(int k=0;k<tail;k++){
        int i=sequence[k],j=to[i];
        if(j<0)continue;
        area[j]+=area[i];
        if(!--count[j])sequence[tail++]=j;
    }
    for(int k=tail-1;k>=0;k--){
        int i=sequence[k];
        basin[i]=to[i]<0?(area[i]?i+1:0):basin[to[i]];
    }
    return tail;
}
extern "C" void accumulate(int N,int threshold,int* seq,int* to,int* area,unsigned char* order,float* rain){
    vector<unsigned char> ties(N);
    for(int k=0;k<N;k++){
        int i=seq[k],j=to[i];
        if(j<0)continue;
        rain[j]+=rain[i];
        if(area[i]<threshold)continue;
        if(!order[i])order[i]=1;
        else if(ties[i])order[i]++;
        if(order[i]>order[j]){order[j]=order[i];ties[j]=0;}
        else if(order[i]==order[j])ties[j]=1;
    }
}
