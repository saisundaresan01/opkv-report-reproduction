// Fixed-cohort, strict-mask OP/Ordered FIFO cache. No model or token prediction.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace py = pybind11;
using Key = uint64_t;
static Key key(int owner, int id) { return (Key(uint32_t(owner)) << 32) | uint32_t(id); }
struct Page { int id, owner, request; std::vector<int> tokens; };
struct Use { int id; std::vector<int> tokens; std::vector<bool> mask; int tier; };
struct Result {
    std::vector<int> table, slots, miss_ids, created_ids, source_blocks, source_slots;
    std::vector<bool> mask;
    std::vector<int64_t> tokens;
    // gpu, cpu, new, recalled, moved pages, ordered gpu, ordered cpu
    std::array<int64_t,7> counts{};
};
class Pool {
    int capacity, block, threshold, cpu_capacity, next_id=0, cpu_count=0;
    bool active=false, lru=false, aggregate=true, hot_reuse=true, full_prefetch=false, keep_prefetch_threshold=false;
    int64_t demotions=0;
    struct Slot { int index; std::list<Key>::iterator order; };
    std::unordered_map<Key,Slot> resident;
    std::list<Key> fifo;
    std::vector<int> free, deferred;
    std::unordered_set<Key> protected_keys;
    std::unordered_map<int,std::deque<Page>> pages;
    std::unordered_map<int,std::deque<std::pair<int,int>>> requests;
    std::unordered_map<int,int> histories;
    int64_t gpu_evictions=0, cpu_evictions=0, cross_evictions=0, invalidations=0;
    bool remove(Key k, bool protect) {
        auto it=resident.find(k); if(it==resident.end()) return false;
        (protect && protected_keys.count(k) ? deferred : free).push_back(it->second.index);
        fifo.erase(it->second.order); resident.erase(it); return true;
    }
    int slot(Key k) {
        auto it=resident.find(k); if(it!=resident.end()) {
            if(lru) fifo.splice(fifo.end(),fifo,it->second.order);
            return it->second.index;
        }
        if(free.empty()) {
            auto victim=std::find_if(fifo.begin(),fifo.end(),[&](Key v){return !protected_keys.count(v);});
            if(victim==fifo.end()) throw std::runtime_error("attention working set exceeds hot capacity");
            remove(*victim,false); ++gpu_evictions;
        }
        int result=free.back(); free.pop_back(); fifo.push_back(k);
        resident.emplace(k,Slot{result,std::prev(fifo.end())}); return result;
    }
    void admit(Page p) {
        if(cpu_count==cpu_capacity) {
            auto best=requests.end();
            for(auto it=requests.begin();it!=requests.end();++it) {
                if(it->second.empty()) continue;
                if(best==requests.end() || it->second.size()>best->second.size() ||
                   (it->second.size()==best->second.size() && it->second.front().second<best->second.front().second)) best=it;
            }
            if(best==requests.end()) throw std::runtime_error("CPU accounting inconsistency");
            auto [o,id]=best->second.front(); best->second.pop_front();
            auto &q=pages.at(o);
            if(q.empty() || q.front().id!=id) throw std::runtime_error("CPU FIFO inconsistency");
            q.pop_front(); remove(key(o,id),true);
            ++cpu_evictions; cross_evictions += best->first != p.request;
        } else ++cpu_count;
        requests[p.request].emplace_back(p.owner,p.id); pages[p.owner].push_back(std::move(p));
    }
public:
    Pool(int capacity,int block,double ratio,int cpu_capacity,bool lru=false,bool aggregate=true,bool hot_reuse=true,bool full_prefetch=false,bool keep_prefetch_threshold=false):capacity(capacity),block(block),threshold(std::ceil(block*ratio)),cpu_capacity(cpu_capacity),lru(lru),aggregate(aggregate),hot_reuse(hot_reuse),full_prefetch(full_prefetch),keep_prefetch_threshold(keep_prefetch_threshold) {
        if(full_prefetch && (!aggregate || !hot_reuse)) throw std::invalid_argument("full prefetch requires aggregation and reuse");
        if(capacity<1 || block<1 || block>32 || ratio<=0 || ratio>1 || cpu_capacity<1) throw std::invalid_argument("invalid pool dimensions");
        for(int i=capacity-1;i>=0;--i) free.push_back(i);
    }
    void begin() { if(active) throw std::runtime_error("nested batch"); active=true; protected_keys.clear();
        if(!hot_reuse) {
            std::vector<Key> expired; for(Key k:fifo) if(int32_t(k & 0xffffffffu)>=0) expired.push_back(k);
            for(Key k:expired) {remove(k,false);++demotions;}
        }
    }
    void end() { if(!active) throw std::runtime_error("no batch"); free.insert(free.end(),deferred.begin(),deferred.end()); deferred.clear(); protected_keys.clear(); active=false; }
    Result recall(int owner,int request,const std::vector<int>& selected,int history) {
        if(!active || owner<0 || request<0 || history<1 || selected.empty()) throw std::invalid_argument("invalid recall");
        auto prev=histories.find(owner);
        if(prev!=histories.end()) {
            if(history<prev->second) throw std::invalid_argument("history shrank");
            if(prev->second%block && remove(key(owner,-1-(prev->second-1)/block),false)) ++invalidations;
        }
        histories[owner]=history;
        std::vector<uint8_t> remaining(history,0);
        for(int id:selected) { if(id<0 || id>=history || remaining[id]) throw std::invalid_argument("invalid selected token"); remaining[id]=1; }
        auto match=[&](const std::vector<int>& ids){int n=0; for(int t:ids) {if(t>=history) throw std::runtime_error("invalid cached token"); n+=remaining[t];} return n;};
        int op_threshold=(full_prefetch && !keep_prefetch_threshold)?1:threshold;
        std::array<std::vector<Page>,2> candidates;
        for(const auto &p:pages[owner]) if(match(p.tokens)>=op_threshold) candidates[resident.count(key(owner,p.id))?0:1].push_back(p);
        std::vector<Use> used;
        auto emit=[&](int id,const std::vector<int>& tokens,int tier){
            Use u{id,tokens,{},tier}; for(int t:tokens){u.mask.push_back(remaining[t]);remaining[t]=0;} used.push_back(std::move(u));
        };
        for(int tier=0;tier<2;++tier) for(const auto &p:candidates[tier]) if(match(p.tokens)>=op_threshold) emit(p.id,p.tokens,tier);
        std::array<std::vector<std::pair<int,std::vector<int>>>,2> ordered;
        std::vector<int> residual;
        for(int first=0;first<history;first+=block) {
            int n=0; for(int t=first;t<std::min(first+block,history);++t) n+=remaining[t];
            if(!n) continue;
            if(n>=(aggregate?threshold:1)) {
                std::vector<int> ids;for(int t=first;t<std::min(first+block,history);++t) ids.push_back(t);
                int id=-1-first/block;ordered[resident.count(key(owner,id))?0:1].emplace_back(id,std::move(ids));
            } else for(int t=first;t<std::min(first+block,history);++t) if(remaining[t]) residual.push_back(t);
        }
        for(int tier=0;tier<2;++tier) for(auto &p:ordered[tier]) emit(p.first,p.second,tier);
        std::vector<Page> created;
        for(size_t start=0;start<residual.size();start+=block) {
            std::vector<int> ids(residual.begin()+start,residual.begin()+std::min(start+block,residual.size()));
            int id=next_id++;created.push_back(Page{id,owner,request,ids});emit(id,ids,2);
        }
        for(const auto &u:used) protected_keys.insert(key(owner,u.id));
        Result out;
        std::vector<Key> borrowed;
        if(full_prefetch) {
            std::unordered_set<int> seen;
            for(const auto &p:created) {
                out.created_ids.push_back(p.id);
                for(int t:p.tokens) if(seen.insert(t/block).second) {
                    Key k=key(owner,-1-t/block); auto it=resident.find(k);
                    if(it!=resident.end()) {
                        out.source_blocks.push_back(t/block);out.source_slots.push_back(it->second.index);
                        if(protected_keys.insert(k).second) borrowed.push_back(k);
                    }
                }
            }
        }
        for(const auto &u:used) {
            Key k=key(owner,u.id);bool hit=resident.count(k);int pos=slot(k);
            out.table.push_back(pos);out.mask.insert(out.mask.end(),u.mask.begin(),u.mask.end());out.mask.resize(out.table.size()*block,false);
            ++out.counts[3]; if(u.tier==0) ++out.counts[0]; else if(u.tier==1) ++out.counts[1]; else ++out.counts[2];
            if(u.id<0) ++out.counts[u.tier==0?5:6];
            if(!hit) {if(full_prefetch) out.miss_ids.push_back(u.id);out.slots.push_back(pos);out.tokens.insert(out.tokens.end(),u.tokens.begin(),u.tokens.end());out.tokens.resize(out.slots.size()*block,-1);++out.counts[4];}
        }
        for(Key k:borrowed) protected_keys.erase(k);
        for(auto &p:created) admit(std::move(p));
        return out;
    }
    int64_t forced_demotions() const{return demotions;}
    std::array<int64_t,4> counters() const{return {gpu_evictions,cpu_evictions,cross_evictions,invalidations};}
};
PYBIND11_MODULE(_opkv_pool,m) {
    py::class_<Result>(m,"Result").def_readonly("table",&Result::table).def_readonly("mask",&Result::mask).def_readonly("slots",&Result::slots).def_readonly("tokens",&Result::tokens).def_readonly("counts",&Result::counts).def_readonly("miss_ids",&Result::miss_ids).def_readonly("created_ids",&Result::created_ids).def_readonly("source_blocks",&Result::source_blocks).def_readonly("source_slots",&Result::source_slots);
    py::class_<Pool>(m,"Pool").def(py::init<int,int,double,int,bool,bool,bool,bool,bool>(),py::arg("capacity"),py::arg("block"),py::arg("ratio"),py::arg("cpu_capacity"),py::arg("lru")=false,py::arg("aggregate")=true,py::arg("hot_reuse")=true,py::arg("full_prefetch")=false,py::arg("keep_prefetch_threshold")=false).def("begin",&Pool::begin).def("end",&Pool::end).def("recall",&Pool::recall,py::call_guard<py::gil_scoped_release>()).def("counters",&Pool::counters).def("forced_demotions",&Pool::forced_demotions);
}
