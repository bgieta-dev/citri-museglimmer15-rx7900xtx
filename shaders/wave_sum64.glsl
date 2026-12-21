#ifndef SUM64_TYPE
#define SUM64_TYPE float
#endif
SUM64_TYPE sum64(SUM64_TYPE x) {
#ifdef SUBGROUP_SUM
    return subgroupAdd(x);
#else
    scratch[lane] = x;
    barrier();
    for (uint s=32; s>0; s/=2) {
        if (lane<s) scratch[lane] += scratch[lane+s];
        barrier();
    }
    SUM64_TYPE total = scratch[0];
    barrier();
    return total;
#endif
}
