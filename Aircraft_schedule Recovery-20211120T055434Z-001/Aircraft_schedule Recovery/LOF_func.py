#Solving the subproblem
#Checks extensions of LOF conditions
from ExcelToObjects import *

import copy

def check_conditions(f, airplane_avail_time, avail_port, c=None):
    f1=f2=f3=0
    f2=1
    #Condition 1 : Night curfew
    if f.dur+airplane_avail_time<27*60:
        f1=1
        
    #Condition 2 and 3: Aircraft airport Compatibility and smaller-aircraft/larger aircraft  conditions.   
    #if c is not None:
        
        #if compat.loc[c][f.dest]!=1:
            #f2=0
        #if aircraft_type[f.aircraft]<=aircraft_type[c]:
            #f3=1
    #else:
        #f3 = 1 
         
    if f1==1:# and f2==1: # and f3==1:
        return 1
    else:
        return 0

'''Chance for improving readability. Instead of two modes of the function, define "max(f.dep, l.avail_time_end)"'''

def create_next_l(l , f, notam_obj_dict, mode, dual1, dual2_,dual3):
    #Create next level lof by adding f in the lof l. Two modes of the function 
    if mode==1:
        max_time = 0
        if l.port_end in list(notam_obj_dict.keys()):
            if l.avail_time_end>=notam_obj_dict[l.port_end].start and l.avail_time_end<=notam_obj_dict[l.port_end].end:
                max_time = notam_obj_dict[l.port_end].end + f.dur + 30
            else:
                max_time = l.avail_time_end+f.dur + 30 
        if f.dest in list(notam_obj_dict.keys()):
            if l.avail_time_end+f.dur>=notam_obj_dict[f.dest].start and l.avail_time_end+f.dur<=notam_obj_dict[f.dest].end:
                t_av = notam_obj_dict[f.dest].end + 30
                if t_av>max_time:
                    max_time=t_av
            else:
                max_time = max(l.avail_time_end+f.dur + 30, max_time)
        if l.port_end not in list(notam_obj_dict.keys()) and f.dest not in list(notam_obj_dict.keys()):
            max_time = l.avail_time_end+f.dur + 30 
        new_l=lof(l.flights+[f], max_time, f.dest, l.cost+20*(max_time-f.arr-30),\
               l.info + "\n"+str(f.num)+" "+ f.orig+" "+f.dest+ " "\
                +hour_min(max_time - f.dur - 30)+" "+\
                hour_min(max_time-30))       
                
    elif mode==2:
        max_time = 0
        if f.orig in list(notam_obj_dict.keys()):
            if f.dep>=notam_obj_dict[f.orig].start and f.dep<=notam_obj_dict[f.orig].end:
                max_time = notam_obj_dict[f.orig].end + f.dur + 30
            else:
                max_time = f.arr + 30 
        if f.dest in list(notam_obj_dict.keys()):
            if f.dep+f.dur>=notam_obj_dict[f.dest].start and f.dep+f.dur<=notam_obj_dict[f.dest].end:
                t_av = notam_obj_dict[f.dest].end + 30
                if t_av>max_time:
                    max_time=t_av
            else:
                max_time = max(f.arr + 30,max_time)
        if f.orig not in list(notam_obj_dict.keys()) and f.dest not in list(notam_obj_dict.keys()):
            max_time = f.arr + 30 
        new_l=lof(l.flights+[f], max_time, f.dest, l.cost+20*(max_time-f.arr-30),\
               l.info + "\n"+str(f.num)+" "+ f.orig+" "+f.dest+ " "\
                +hour_min(max_time - f.dur - 30)+" "+\
                hour_min(max_time-30))      
    if max_time>27*60:
        return -1
    
    new_l.calc_red(dual1, dual2_, dual3)
    if l.avail_time_end-30 == new_l.avail_time_end- f.dur - 30:
        print("Error in flight ",f.num)
    return new_l
    
    
def create_next_l2(l , f, notam_obj_dict, mode, dual1, dual2_,dual3):
    #Create next level lof by adding f in the lof l. Two modes of the function 
    if mode==1:
        max_time = 0
        if l.port_end in list(notam_obj_dict.keys()):
            if l.avail_time_end>=notam_obj_dict[l.port_end].start and l.avail_time_end<=notam_obj_dict[l.port_end].end:
                max_time = notam_obj_dict[l.port_end].end + f.dur + 30
            else:
                max_time = l.avail_time_end+f.dur + 30 
        if f.f2.dest in list(notam_obj_dict.keys()):
            if l.avail_time_end+f.dur>=notam_obj_dict[f.f2.dest].start and l.avail_time_end+f.dur<=notam_obj_dict[f.f2.dest].end:
                t_av = notam_obj_dict[f.f2.dest].end + 30
                if t_av>max_time:
                    max_time=t_av
            else:
                max_time = max(l.avail_time_end+f.dur + 30, max_time)
        if l.port_end not in list(notam_obj_dict.keys()) and f.f2.dest not in list(notam_obj_dict.keys()):
            max_time = l.avail_time_end+f.dur + 30 
        new_l=lof(l.flights+[f.f1, f.f2], max_time, f.f2.dest,l.cost+40*(max_time-f.arr-30)+f.cost,\
               l.info + "\n"+str(f.f1.num)+"-"+str(f.f2.num)+" "+ f.f1.orig+" "+f.f2.dest+ " "\
                +hour_min(max_time - f.dur - 30)+" "+hour_min(max_time - 30))       

    #Start editing from here..
    elif mode==2:
        max_time = 0
        if f.f1.orig in list(notam_obj_dict.keys()):
            if f.dep>=notam_obj_dict[f.f1.orig].start and f.dep<=notam_obj_dict[f.f1.orig].end:
                max_time = notam_obj_dict[f.f1.orig].end + f.dur + 30
            else:
                max_time = f.f1.arr.hour*60 + f.f1.arr.minute + 30 
        if f.f2.dest in list(notam_obj_dict.keys()):
            if f.dep+f.dur>=notam_obj_dict[f.f2.dest].start and f.dep+f.dur<=notam_obj_dict[f.f2.dest].end:
                t_av = notam_obj_dict[f.f2.dest].end + 30
                if t_av>max_time:
                    max_time=t_av
            else:
                max_time = max(f.arr + 30,max_time)
        if f.f1.orig not in list(notam_obj_dict.keys()) and f.f2.dest not in list(notam_obj_dict.keys()):
            max_time = f.arr + 30 
        new_l=lof(l.flights+[f.f1,f.f2], max_time, f.f2.dest, l.cost+40*(max_time-f.arr-30)+f.cost,\
               l.info + "\n"+ str(f.f1.num)+"-"+str(f.f2.num)+" "+ f.f1.orig+" "+f.f2.dest+ " "\
                +hour_min(max_time - f.dur - 30)+" "+hour_min(max_time - 30))  
        #new_l.display()
        #print("Cost of above LOF is:",new_l.cost)
    if max_time>27*60:
        return -1 
    
    new_l.calc_red(dual1, dual2_, dual3)
    if l.avail_time_end-30 == new_l.avail_time_end- f.dur - 30:
        print("Error in flight ",f.num)
    return new_l
    
# grows next layer into the list of LOF
def add_nex(L, startflights, notam_obj_dict, dual1, dual2_, dual3, c=None):       
    if L==[]:
        return 0

    next_L=L[:]   #Grow next layer of Line of Flights
    flag=0
    backup = []
    for l in L:
        flag_l=0
        if c in list(maint_obj_dict.keys()) and\
        l.avail_time_end+900>maint_obj_dict[c].start\
        and 'm' not in l.flights:
            if l.port_end in maint_obj_dict[c].airport:
                if l.avail_time_end-30>maint_obj_dict[c].start:
                    next_L.remove(l)
                    continue
                elif l.avail_time_end+300>maint_obj_dict[c].start:
                    new_l = lof(l.flights+['m'], maint_obj_dict[c].end,l.port_end, l.cost,\
                               l.info+"\n Maintenance:"+str(maint_obj_dict[c].end-maint_obj_dict[c].start)+" min")
                    next_L.append(new_l)
                    next_L.remove(l)
                    flag = 1
                    continue
                else:
                    new_l = lof(l.flights+['m'], maint_obj_dict[c].end,l.port_end, l.cost,\
                               l.info+"\n Maintenance:"+str(maint_obj_dict[c].end-maint_obj_dict[c].start)+" min")
                    next_L.append(new_l)
                
            elif l.avail_time_end+120>maint_obj_dict[c].start:
                next_L.remove(l)
                continue
            
        
        for f in startflights[l.port_end]:
            #Start here : if l.avail_time is within 2 hour early of maintent deadline or exceeds then maintain the aircraft
            if f.dur+l.avail_time_end<27*60 and l.avail_time_end-(f.dep)>=0 and l.is_f(f)==0 and check_conditions(f, l.avail_time_end, l.port_end, c):
            #and compat[c][f.dest]==1:
                if create_next_l(l , f, notam_obj_dict, 1, dual1, dual2_,dual3)!=-1:
                    flag_l=1
                    flag=1
                    new_l = create_next_l(l , f, notam_obj_dict, 1, dual1, dual2_,dual3)
                    next_L.append(new_l)
            elif f.dur+f.dep<27*60 and l.avail_time_end-(f.dep)<=0 and l.is_f(f)==0 and check_conditions(f, f.dep, f.orig, c):
            #compat[c][f.dest]==1:
                if create_next_l(l , f, notam_obj_dict, 2, dual1, dual2_,dual3)!=-1:
                    flag_l=1
                    flag=1
                    new_l = create_next_l(l , f, notam_obj_dict, 2, dual1, dual2_,dual3)
                    next_L.append(new_l)

        for f in start_club[l.port_end]:
            #Start here : if l.avail_time is within 2 hour early of maintent deadline or exceeds then maintain the aircraft
            if f.dur+l.avail_time_end<27*60 and l.avail_time_end-(f.dep)>=0 and l.is_f(f.f1)==0 and l.is_f(f.f2)==0\
            and check_conditions(f.f1, l.avail_time_end, f.f1.orig, c) and check_conditions(f.f2, l.avail_time_end, f.f2.orig, c) :
            #and compat[c][f.dest]==1:
                if create_next_l2(l , f, notam_obj_dict, 1, dual1, dual2_,dual3)!=-1:
                    flag_l=1
                    flag=1
                    new_l = create_next_l2(l , f, notam_obj_dict, 1, dual1, dual2_,dual3)
                    next_L.append(new_l)
            elif f.dur+f.dep<27*60 and l.avail_time_end-(f.dep)<=0 and l.is_f(f.f1)==0 and l.is_f(f.f2)==0 and check_conditions(f.f1, f.dep, f.f1.orig, c) and check_conditions(f.f2, f.dep, f.f2.orig, c) :
            #compat[c][f.dest]==1:
                if create_next_l2(l , f, notam_obj_dict, 2, dual1, dual2_,dual3)!=-1:
                    flag_l=1
                    flag=1
                    new_l = create_next_l2(l , f, notam_obj_dict, 2, dual1, dual2_,dual3)
                    next_L.append(new_l)
        if flag_l==1:
            next_L.remove(l)
            if len(l.flights)>=3:
                backup.append(l)
                    
    #next_L[-1].display()
    L[:]=next_L
    #L[-1].display()
    return flag,backup
    
#Domination step: Delete the elements with greater cost ending at the same airport
def domination(L):
    if len(L) == 0:
        return []
    non_dom = []
    port_end=[]
    for l in L:
        if l.port_end not in port_end:
            port_end.append(l.port_end)
    for p in port_end:
        L_best = []
        for l in L:
            if l.port_end==p:
                flag = 1
                mark = []
                for l2 in L_best:
                    if l2.red_cost<l.red_cost and l2.avail_time_end<l.avail_time_end:
                        flag = 0
                    elif l2.red_cost>l.red_cost and l2.avail_time_end>l.avail_time_end:
                        mark.append(l2)
                for m in mark:
                    L_best.remove(m)
                if flag:
                    L_best.append(l)
        non_dom.extend(L_best)
    return non_dom
    
def create_LOFs( start_time, start_airport,  dual1, dual2,dual3, i):
    print(startflights)
    print("started:",i)
    L = [lof([], start_time,start_airport, 0, " ")]
    
    backup = []
    dual2_ = dual2[i]
    flag=1
    while flag==1 and add_nex(copy.deepcopy(L), startflights, notam_obj_dict, dual1, dual2_,dual3,i)!=0:
        flag,backup_new = add_nex(L, startflights, notam_obj_dict, dual1, dual2_, dual3,i)
        backup.extend(backup_new)
        # Chance for improvement is merge backup here and then dominate
        non_dominated = domination(L)
        '''
        mark_p = []
        for l_ in non_dominated:
            for l2_ in backup:
                if l_.flights == l2_.flights:
                    mark_p.append(l_)
        for l_ in mark_p:
            non_dominated.remove(l_)'''
        L = non_dominated[:]
    if L+backup == []:
        return(i, lof([], 1440,start_airport, 28800, " "))
    else:
        return (i,min(L+backup, key = lambda x: x.red_cost))




def prime_factor(value, Pos_lof_c,backup_c, startflights, start_time, start_airport, notam_obj_dict, dual1, dual2,dual3):
    factors = []
    for divisor in range(2, value-1):
        quotient, remainder = divmod(value, divisor)
        if not remainder:
            factors.extend(prime_factor(divisor, Pos_lof_c,backup_c, startflights, start_time, start_airport, notam_obj_dict, dual1, dual2,dual3))
            factors.extend(prime_factor(quotient, Pos_lof_c,backup_c, startflights, start_time, start_airport, notam_obj_dict, dual1, dual2,dual3))
            break
        else:
            factors = [value]
    return factors


