#AKANDWANAHO JOB 2026/BSE/262/PS
#ABAASA DSRIE  2026/BSE/261/PS
#MURAMUZI ISRAEL 2026/BCS/138/PS
#MULUNGI DOREEN 2026/BCS/  /PS
#ODONGO SYLUS 2026/BSE/206
cows=[1,1,1]
def the_nine_five(cows):
    herd1=cows[0]
    herd2=cows[1]
    herd3=cows[2]
    if (herd1 ==0 or herd2 == 0 or herd3 == 0) and (herd1 == 1 or herd2 == 1 or herd3 == 1):
            if herd1 > 1:
                herd1 = 0
                return([herd1,herd2,herd3])
            if herd2 > 1:
                herd2 = 0
                return([herd1,herd2,herd3])
            if herd3 > 1:
                herd3 = 0
                return([herd1,herd2,herd3])
    elif (herd1==0 or herd2==0 or herd3==0) and (herd1!=1 or herd2!=1 or herd3!=1):
        if herd1==0 and herd2!= 1 and herd3!=1:
            herd2=herd2-1
            return([herd1,herd2,herd3])
        elif herd2==0 and herd1!= 1 and herd3!=1:
            herd2==herd3-1
            return([herd1,herd2,herd3])
        elif herd3==0 and herd2 != 1 and herd1!=1:
            herd1=herd1-1
            return([herd1,herd2,herd3])
    elif (herd1>=1 and herd2>=1 and herd3>=1):
        if herd1>=1:
            herd1=0
            return([herd1,herd2,herd3])
        elif herd2>=1:
            herd2=0
            return([herd1,herd2,herd3])
        elif herd3>=1:
            herd3=0
            return([herd1,herd2,herd3])

    elif (herd1>=1 and herd2>=1 or herd3>=1) or (herd1>=1 and herd3>=1 or herd2>=1) or(herd2>=1 and herd3>=1 or herd1>=1):
        herd3=1
        return([herd1,herd2,herd3])
        
   

    return([ herd1,herd2,herd3])

print(the_nine_five(cows))